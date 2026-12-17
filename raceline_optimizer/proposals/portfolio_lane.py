"""One spawn-isolated floor solver; only the caller may qualify its output."""
from dataclasses import dataclass
import multiprocessing as mp
from queue import Empty, SimpleQueue
from threading import Thread
import time


_TERMINAL_EVENTS = frozenset(('result', 'timeout', 'failure'))
_EOF = object()


def _floor(request, sink):
    # Import the native worker inside the child, not in the reader or controller.
    from raceline_optimizer.proposals.margin_lane import floor_worker
    floor_worker(request, sink)


def _worker_entry(target, request, sink):
    try:
        target(request, sink)
    finally:
        sink.close()


def _read(receiver, messages):
    # poll() followed by recv() on the controller can still block while an
    # array-sized frame is in flight. Only this daemon does blocking reads.
    try:
        while True:
            messages.put(receiver.recv())
    except EOFError:
        pass
    except Exception as error:
        messages.put({'event': 'failure', 'error': f'floor lane pipe failed: {error}'})
    finally:
        receiver.close()
        messages.put(_EOF)


@dataclass(frozen=True)
class LaneTerminal:
    metadata: object
    message: dict


@dataclass
class _Job:
    process: object
    reader: Thread
    messages: SimpleQueue
    metadata: object


class PortfolioLane:
    """One live job; all methods are called by the coordinator thread.

    ``drain`` and ``close`` return ``(events, terminal)``. Metadata stays in
    the parent. Neither a worker's result nor a timeout draft is a proof.
    Silence is never a failure. Only explicit ``close`` may request process
    termination, after giving the child a bounded chance to return its draft.
    """

    def __init__(self, *, target=None, context=None):
        self._target = _floor if target is None else target
        self._context = mp.get_context('spawn') if context is None else context
        self._job = None
        self._retired = []
        self._closed = False

    @property
    def active(self):
        return self._job is not None

    def start(self, request, metadata):
        if self._closed:
            raise RuntimeError('floor lane is closed')
        if self.active:
            raise RuntimeError('floor lane already has an outstanding job')
        self._reap()
        receiver, sender = self._context.Pipe(duplex=False)
        messages = SimpleQueue()
        process = self._context.Process(target=_worker_entry, args=(self._target, request, sender))
        try:
            process.start()
        except BaseException:
            receiver.close()
            process.close()
            raise
        finally:
            # Without this, an exiting worker would not cause EOF in parent.
            sender.close()
        reader = Thread(target=_read, args=(receiver, messages), daemon=True, name='floor-lane-pipe')
        self._job = _Job(process, reader, messages, metadata)
        reader.start()

    def _reap(self):
        live = []
        for job in self._retired:
            job.process.join(0)
            if job.process.exitcode is None:
                live.append(job)
            else:
                job.process.close()
        self._retired = live

    def _finish(self, message):
        job, self._job = self._job, None
        self._retired.append(job)
        return job.metadata, message

    def _drain_pairs(self):
        self._reap()
        events = []
        job = self._job
        if job is not None:
            while True:
                try:
                    message = job.messages.get_nowait()
                except Empty:
                    break
                if message is _EOF:
                    job.process.join(0)
                    events.append(self._finish({'event': 'failure', 'error': 'floor lane exited without a terminal result',
                                                'exitcode': job.process.exitcode}))
                    break
                if not isinstance(message, dict) or not isinstance(message.get('event'), str):
                    events.append(self._finish({'event': 'failure', 'error': 'invalid floor lane message'}))
                    break
                if message['event'] in _TERMINAL_EVENTS:
                    events.append(self._finish(message))
                    break
                events.append((job.metadata, message))
        return events

    @staticmethod
    def _split(pairs):
        if pairs and pairs[-1][1]['event'] in _TERMINAL_EVENTS:
            metadata, message = pairs.pop()
            terminal = LaneTerminal(metadata, message)
        else:
            terminal = None
        return [message for _, message in pairs], terminal

    def drain(self):
        return self._split(self._drain_pairs())

    def close(self, *, grace=1.):
        """Call after the explicit campaign stop; flush terminal/draft if available."""
        if not 0 <= grace < float('inf'):
            raise ValueError('invalid floor cleanup grace')
        self._closed = True
        events = self._drain_pairs()
        if self._job is not None:
            self._job.reader.join(grace)
            events.extend(self._drain_pairs())
        unfinished = [*self._retired]
        if self._job is not None:
            unfinished.append(self._job)
        for job in unfinished:
            if job.process.exitcode is None:
                try:
                    job.process.terminate()
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + .2
        for job in unfinished:
            job.process.join(max(0., deadline-time.monotonic()))
            job.reader.join(max(0., deadline-time.monotonic()))
        events.extend(self._drain_pairs())
        if self._job is not None:
            events.append(self._finish({'event': 'failure', 'error': 'floor lane closed without a terminal result'}))
        # A child ignoring normal terminate cannot block coordinator shutdown.
        for job in self._retired:
            if job.process.exitcode is None:
                try:
                    job.process.kill()
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + .2
        for job in self._retired:
            job.process.join(max(0., deadline-time.monotonic()))
        self._reap()
        return self._split(events)
