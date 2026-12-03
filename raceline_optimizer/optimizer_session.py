"""Private, restartable launcher for the protected offline Practice campaign.

Only the original local manifest selects files and code. Clients can request
exactly start, pause or resume. An inherited process lock, not a stored PID,
keeps one worker in charge even when the dashboard exits or is restarted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid

REPO = Path(__file__).resolve().parents[1]
MAP_REL = Path('f1tenth_planning/maps/practice.pgm')
HERE = Path(__file__).resolve().parent
SCHEMA = 'sdu-optimizer-session-config/v1'
STATE_SCHEMA = 'sdu-optimizer-session-state/v1'
ENGINE = 'autonomous-spatial-chain/v1'
CODE = ('optimizer_session.py', 'spatial_chain.py', 'spatial_chain_policy.py',
        'autonomous_policy.py', 'spatial_producer.py', 'spatial_producer_geometry.py',
        'spatial_producer_projection.py', 'spatial_producer_portfolio.py',
        'autonomous_search.py', 'command_campaign.py')
KEYS = {'schema', 'track', 'engine', 'repo', 'state_dir', 'witness', 'witness_sha256',
        'binding', 'binding_sha256', 'minimum_packets', 'code_sha256'}
STATES = {'idle', 'running', 'pausing', 'paused', 'exhausted', 'failed'}
LIVE = {'running', 'pausing'}
ACTIONS = ('start', 'pause', 'resume')
_HEX = re.compile(r'[a-f0-9]{64}\Z')
_UUID = re.compile(r'[a-f0-9]{32}\Z')
MAX_JSON = 1 << 20
MAX_SLICE_TURNS = 18
REASONS = {'not_started','offline_search_running','finishing_current_slice',
           'paused_at_checkpoint','interrupted_worker','configured_search_exhausted',
           'worker_launch_failed','engine_failed'}


class SessionConflict(RuntimeError):
    """The requested transition is not available in the current state."""


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with _regular(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _hex(value):
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _uid(value):
    return isinstance(value, str) and _UUID.fullmatch(value) is not None


def _canonical(value, *, exists=True):
    p = Path(value)
    if not p.is_absolute() or p.resolve(strict=exists) != p:
        raise ValueError('local path must be absolute, canonical and not a symlink')
    return p


def _regular(value):
    p = _canonical(value)
    if not stat.S_ISREG(p.stat().st_mode):
        raise ValueError('expected a regular file, not a link or device')
    return p


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('duplicate JSON key')
        out[key] = value
    return out


def _invalid_constant(_):
    raise ValueError('nonfinite JSON value')


def read_json(path):
    p = _regular(path)
    with p.open('rb') as stream:
        raw = stream.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError('oversized session JSON')
    out = json.loads(raw, object_pairs_hook=_object, parse_constant=_invalid_constant)
    if not isinstance(out, dict):
        raise ValueError('expected a JSON object')
    return out


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, data, *, new=False):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError('unsafe session file')
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(data, out, sort_keys=True, allow_nan=False)
            out.write('\n')
            out.flush()
            os.fsync(out.fileno())
            if new:
                os.link(temporary, path, follow_symlinks=False)
            else:
                os.replace(temporary, path)
            _sync_dir(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def _private_dir(path):
    p = _canonical(path, exists=False)
    p.mkdir(mode=0o700, exist_ok=True)
    s = _canonical(p).stat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.geteuid() or s.st_mode & 0o077:
        raise ValueError('session state directory must be user-owned and private (0700)')
    return p


def _open_private(path, *, append=False):
    access = os.O_WRONLY | os.O_APPEND if append else os.O_RDWR
    fd = os.open(path, access | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode) or s.st_uid != os.geteuid() or s.st_mode & 0o077 or s.st_nlink != 1:
        os.close(fd)
        raise ValueError('session lock/log must be a private regular file')
    return fd


def _flock(fd, flags):
    try:
        fcntl.flock(fd, flags)
        return True
    except BlockingIOError:
        return False


def _same_inode(left, right):
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


class OptimizerSession:
    """A trusted local session. Safe to open from multiple dashboard instances."""

    def __init__(self, config_path: Path):
        self.config_path = _regular(Path(config_path).absolute())
        config = read_json(self.config_path)
        config_sha = sha(self.config_path)
        if config != read_json(self.config_path) or sha(self.config_path) != config_sha:
            raise ValueError('session manifest changed while being read')
        if (set(config) != KEYS or config['schema'] != SCHEMA or config['track'] != 'practice'
                or config['engine'] != ENGINE or _canonical(config['repo']) != REPO
                or type(config['minimum_packets']) is not int or not 30 <= config['minimum_packets'] <= 512
                or not _hex(config['binding_sha256']) or not _hex(config['witness_sha256'])
                or not isinstance(config['code_sha256'], dict) or set(config['code_sha256']) != set(CODE)
                or not all(_hex(v) for v in config['code_sha256'].values())):
            raise ValueError('invalid local Practice session manifest')
        self.config = config
        self.config_sha = config_sha
        self.witness = _regular(config['witness'])
        self.binding = _regular(config['binding'])
        self.report = _regular(self.witness.with_name('report.json'))
        self.map_path = _regular(REPO / MAP_REL)
        self.map_yaml = _regular(self.map_path.with_suffix('.yaml'))
        private = _canonical(config['state_dir'], exists=False)
        if (private == REPO or private.is_relative_to(REPO) or REPO.is_relative_to(private)
                or any(p.is_relative_to(private) for p in (self.config_path,self.witness,self.binding,self.report))):
            raise ValueError('session state must be separate from the checkout and trusted inputs')
        self._verify_pins()
        self.private = _private_dir(private)
        self.workspace = self.private/'campaign'
        self.state_file = self.private/'session.json'
        self.control_path = self.private/'control.lock'
        self.owner_path = self.private/'owner.lock'

    def _verify_pins(self):
        c = self.config
        if (sha(self.config_path) != self.config_sha or sha(self.binding) != c['binding_sha256']
                or sha(self.witness) != c['witness_sha256']):
            raise ValueError('trusted session input changed')
        b = read_json(self.binding)
        if (b.get('witness_sha256') != c['witness_sha256'] or b.get('report_sha256') != sha(self.report)
                or b.get('map_sha256') != sha(self.map_path) or b.get('yaml_sha256') != sha(self.map_yaml)
                or not _hex(b.get('source_plant_sha256')) or b.get('required_margin_m') != .05
                or 'rear_slip_limit' not in b or b['rear_slip_limit'] is not None):
            raise ValueError('Practice binding does not pin the expected complete source contract')
        for file in CODE:
            if sha(HERE/file) != c['code_sha256'][file]:
                raise ValueError('configured search software changed')
        self.source = b['source_plant_sha256']
        self.map_sha = b['map_sha256']

    @contextmanager
    def _control(self):
        fd = _open_private(self.control_path)
        try:
            _flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _lock_owner(self):
        fd = _open_private(self.owner_path)
        if _flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB):
            return fd
        os.close(fd)
        return None

    def _empty(self):
        return dict(schema=STATE_SCHEMA, config_sha256=self.config_sha, state='idle',
                    reason='not_started', session_id=None, token=None, updated_at=None,
                    in_flight=False, turns=0, head=None, best=None, next_decision=None,
                    stop_reason=None, last_decision=None, workspace_id=None)

    def _load(self):
        if not self.state_file.exists() and not self.state_file.is_symlink():
            if self.workspace.exists() or self.workspace.is_symlink():
                raise ValueError('will not adopt an unowned campaign')
            return self._empty()
        st = read_json(self.state_file)
        if (set(st) != set(self._empty()) or st['schema'] != STATE_SCHEMA
                or st['config_sha256'] != self.config_sha or st['state'] not in STATES - {'idle'}
                or not _uid(st['session_id']) or type(st['in_flight']) is not bool
                or type(st['turns']) is not int or not 0 <= st['turns'] <= 512
                or st['reason'] not in REASONS or not isinstance(st['updated_at'], str)
                or (st['stop_reason'] is not None and not self._stop_reason(st['stop_reason']))
                or (st['next_decision'] is not None and not self._public_decision_valid(st['next_decision']))
                or (st['last_decision'] is not None and not self._last_decision_valid(st['last_decision']))
                or (st['workspace_id'] is not None and not (isinstance(st['workspace_id'],list)
                    and len(st['workspace_id'])==2 and all(type(i) is int and i>=0 for i in st['workspace_id'])))
                or (st['state'] in LIVE) != _uid(st['token'])
                or (st['state'] not in LIVE and (st['in_flight'] or st['token'] is not None))
                or (st['head'] is not None and not _hex(st['head']))
                or (st['best'] is None) != (st['head'] is None)
                or (st['turns'] and st['best'] is None)):
            raise ValueError('invalid or foreign session checkpoint')
        return st

    def _save(self, st):
        st['updated_at'] = now()
        write_json(self.state_file, st)

    def _halt(self, st, state, reason):
        st.update(state=state, reason=reason, token=None, in_flight=False)
        self._save(st)

    def _recover_stale(self, st):
        if st['state'] in LIVE:
            owner = self._lock_owner()
            if owner is not None:
                try:
                    self._halt(st, 'paused', 'interrupted_worker')
                finally:
                    os.close(owner)
        return st

    def _best_paths(self, st):
        best = st['best']
        if best is None:
            return None
        if not isinstance(best, dict) or set(best) != {'path','sha256','report','report_sha256','count','slack'}:
            raise ValueError('invalid recorded independent proof')
        w, r = _regular(best['path']), _regular(best['report'])
        if ((w, r) != (self.witness, self.report)
                and (not w.is_relative_to(self.workspace) or r != w.with_name('report.json')
                     or self._workspace_id()!=st.get('workspace_id'))):
            raise ValueError('recorded evidence escaped its campaign')
        if (sha(w) != best['sha256'] or sha(r) != best['report_sha256']
                or type(best['count']) is not int or not self.config['minimum_packets'] <= best['count'] <= 512
                or not _number(best['slack']) or best['slack'] < 0):
            raise ValueError('independent source evidence changed')
        a = read_json(r)
        if (a.get('status') != 'source_witness_passed' or a.get('source_plant_sha256') != self.source
                or a.get('map_sha256') != self.map_sha or a.get('required_margin_m') != .05
                or 'rear_slip_limit' not in a or a['rear_slip_limit'] is not None
                or a.get('trial_lap_s') != .025 * best['count']
                or a.get('rollout', {}).get('minimum_1ms_footprint_slack_m') != best['slack']):
            raise ValueError('display proof does not match the independent source measurement')
        return w, r

    def _snapshot(self, st):
        state, reason = st['state'], st['reason']
        try:
            self._verify_pins()
            self._best_paths(st)
        except (OSError, ValueError, TypeError, AttributeError):
            state, reason = 'failed', 'evidence_changed'
        best = st['best'] if reason != 'evidence_changed' else None
        return dict(state=state, reason=reason, session_id=st['session_id'], updated_at=st['updated_at'],
                    global_optimum_proven=False,
                    capabilities={'start':state=='idle','pause':state=='running','resume':state=='paused'},
                    campaign=dict(engine=ENGINE, track='practice', minimum_packets=self.config['minimum_packets'],
                                  turns=st['turns'], best_lap_s=round(best['count']*.025,6) if best else None,
                                  best_reserve_m=best['slack'] if best else None, source_only=True,
                                  next_decision=st['next_decision'] if reason!='evidence_changed' else None,
                                  last_decision=st['last_decision'] if reason!='evidence_changed' else None,
                                  stop_reason=st['stop_reason']))

    def status(self):
        with self._control():
            return self._snapshot(self._recover_stale(self._load()))

    def best_evidence(self):
        with self._control():
            try:
                self._verify_pins()
                return self._best_paths(self._load())
            except (OSError, ValueError, TypeError, AttributeError):
                return None

    def _spawn(self, fd, token):
        # The same locked open-file description is held before/after exec.
        # The runner must close it (not unlock it) and never passes it to jobs.
        env = dict(os.environ)
        for key in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP','LD_PRELOAD','LD_LIBRARY_PATH'):
            env.pop(key, None)
        env.update(PYTHONDONTWRITEBYTECODE='1')
        log = _open_private(self.private/'worker.log', append=True)
        try:
            child = subprocess.Popen(
                [sys.executable,'-E','-s','-B',str(HERE/'optimizer_session.py'),
                 '_worker',str(self.config_path),str(fd),token],
                cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, pass_fds=(fd,))
            threading.Thread(target=child.wait, daemon=True).start()
        finally:
            os.close(log)

    def action(self, name):
        if name not in ACTIONS:
            raise ValueError('unrecognized optimizer session action')
        with self._control():
            st = self._recover_stale(self._load())
            state = st['state']
            if name == 'pause':
                if state in ('pausing','paused'):
                    return self._snapshot(st)
                if state != 'running':
                    raise SessionConflict('A pause requires a running search.')
                st.update(state='pausing',reason='finishing_current_slice')
                self._save(st)
                return self._snapshot(st)

            if state == 'running':
                return self._snapshot(st)
            if (name, state) not in (('start','idle'),('resume','paused')):
                raise SessionConflict('That action is not available in the current state.')
            fd = self._lock_owner()
            if fd is None:
                raise SessionConflict('The previous worker is finishing. Retry in a moment.')
            try:
                self._verify_pins()
                self._best_paths(st)
                if self._workspace_id()!=st['workspace_id']:
                    raise ValueError('will not resume an unowned or replaced campaign directory')
                if not st['session_id']:
                    st['session_id'] = uuid.uuid4().hex
                token = uuid.uuid4().hex
                st.update(state='running',reason='offline_search_running',token=token,in_flight=False)
                self._save(st)
                try:
                    self._spawn(fd, token)
                except (OSError, ValueError):
                    self._halt(st, 'failed', 'worker_launch_failed')
                return self._snapshot(st)
            finally:
                os.close(fd)

    def _accept_turn(self, st, result, *, final=False):
        if (not isinstance(result, dict) or result.get('source_only') is not True
                or result.get('runtime_promoted') is not False or result.get('global_optimum_proven') is not False
                or result.get('status') not in ('yielded','stopped') or not _hex(result.get('head'))
                or type(result.get('turns')) is not int or not st['turns'] <= result['turns'] <= 512
                or result['turns'] > st['turns'] + 2
                or (not final and result['turns']<=st['turns'])
                or (result['turns']==st['turns'] and st['head'] is not None and result['head']!=st['head'])
                or not isinstance(result.get('best'), dict)):
            raise ValueError('invalid protected campaign result')
        best = {k:result['best'][k] for k in ('path','sha256','report','report_sha256','count','slack')}
        self._best_paths({'best':best,'workspace_id':st['workspace_id']})
        # The trusted in-process engine builds this decision, never the API
        # caller. Closed public projection: no raw file names/source code.
        next_decision = self._decision_public(result.get('next_decision'))
        last_decision = self._last_decision_public(result.get('last_decision'))
        stop_reason = result.get('stop_reason')
        if not self._stop_reason(stop_reason):
            raise ValueError('invalid protected campaign stop explanation')
        if (result['status']=='yielded')!=(next_decision is not None):
            raise ValueError('protected campaign did not give the next bounded decision')
        st.update(turns=result['turns'],head=result['head'],best=best,next_decision=next_decision,
                  last_decision=last_decision,stop_reason=stop_reason if result['status']=='stopped' else None,
                  in_flight=False)

    @staticmethod
    def _stop_reason(reason):
        return isinstance(reason,str) and re.fullmatch(r'[a-z0-9-]{1,80}',reason) is not None

    @staticmethod
    def _public_decision_valid(row):
        return (isinstance(row,dict) and {'kind','count','reason'} <= row.keys()
                and row.keys() <= {'kind','count','reason','method'}
                and row['kind'] in ('shorter','portfolio')
                and type(row['count']) is int and 30 <= row['count'] <= 512
                and isinstance(row['reason'],str) and 0<len(row['reason'])<=240 and row['reason'].isprintable()
                and ('method' not in row or row['method'] in ('dense','drop','settled','cuts')))

    @classmethod
    def _decision_public(cls,row):
        if row is None:
            return None
        if not isinstance(row,dict) or not isinstance(row.get('turn'),dict):
            raise ValueError('invalid next protected decision')
        turn = row['turn']
        result = dict(kind=turn.get('kind'),count=turn.get('count'),reason=row.get('reason'))
        if turn.get('method') is not None:
            result['method'] = turn['method']
        if not cls._public_decision_valid(result):
            raise ValueError('unexpected protected solver strategy')
        return result

    @staticmethod
    def _last_decision_valid(row):
        return (isinstance(row,dict) and set(row)=={'kind','count','diagnosis','accepted'}
                and row['kind'] in ('shorter','portfolio')
                and type(row['count']) is int and 30<=row['count']<=512
                and OptimizerSession._stop_reason(row['diagnosis'])
                and type(row['accepted']) is bool)

    @classmethod
    def _last_decision_public(cls,row):
        if row is None:
            return None
        if not isinstance(row,dict) or not isinstance(row.get('turn'),dict) or not isinstance(row.get('diagnosis'),dict):
            raise ValueError('invalid last protected decision')
        result = dict(kind=row['turn'].get('kind'),count=row['turn'].get('count'),
                      diagnosis=row['diagnosis'].get('label'),accepted=row.get('accepted'))
        if not cls._last_decision_valid(result):
            raise ValueError('invalid last protected decision')
        return result

    def _workspace_id(self):
        if not self.workspace.exists() and not self.workspace.is_symlink():
            return None
        workspace = _canonical(self.workspace)
        st = workspace.stat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.geteuid():
            raise ValueError('campaign directory is not a trusted local directory')
        return [st.st_dev,st.st_ino]

    def _claimable(self, st, token):
        if st['state'] not in LIVE or st['token'] != token:
            raise RuntimeError('detached worker does not own this active session')

    def worker(self, fd, token):
        if (type(fd) is not int or fd < 3 or not _uid(token)
                or not _same_inode(os.fstat(fd), self.owner_path.stat(follow_symlinks=False))):
            raise ValueError('worker was not launched with the configured ownership descriptor')
        probe=self._lock_owner()
        if probe is not None:
            os.close(probe)
            raise ValueError('worker did not inherit an already held lock')
        if not _flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB):
            raise ValueError('worker descriptor does not own the active lock')
        os.set_inheritable(fd,False)
        try:
            from spatial_chain import run_chain

            def _yield_requested():
                with self._control():
                    st = self._load()
                    self._claimable(st,token)
                    directory=self._workspace_id()
                    if directory is None or (st['workspace_id'] is not None and st['workspace_id']!=directory):
                        raise ValueError('protected campaign directory changed after preflight')
                    if st['workspace_id'] is None:
                        # The trusted engine called this boundary only after
                        # its exact manifest/anchor and fresh replay validated.
                        st['workspace_id']=directory
                        self._save(st)
                    return st['state']=='pausing'

            def _on_turn(result):
                with self._control():
                    st = self._load()
                    self._claimable(st,token)
                    self._accept_turn(st,result)
                    st['in_flight'] = True
                    self._save(st)

            while True:
                with self._control():
                    st = self._load()
                    self._claimable(st,token)
                    if st['state']=='pausing':
                        self._halt(st,'paused','paused_at_checkpoint')
                        return
                    previous_turns = st['turns']
                    st['in_flight'] = True
                    self._save(st)
                self._verify_pins()
                if self._workspace_id()!=st['workspace_id']:
                    raise ValueError('will not enter an unowned or replaced campaign directory')
                result = run_chain(repo=REPO,witness=self.witness,binding=self.binding,
                                   binding_sha256=self.config['binding_sha256'],output=self.workspace,
                                   minimum=self.config['minimum_packets'],margin=.05,rear_slip_limit=None,
                                   jobs_per_run=MAX_SLICE_TURNS,resume=self.workspace.exists(),
                                   adaptive=True,autonomous=True,on_turn=_on_turn,
                                   yield_requested=_yield_requested)
                self._verify_pins()
                with self._control():
                    st = self._load()
                    self._claimable(st,token)
                    self._accept_turn(st,result,final=True)
                    if result['status']=='stopped':
                        self._halt(st,'exhausted','configured_search_exhausted')
                        return
                    if st['state']=='pausing':
                        self._halt(st,'paused','paused_at_checkpoint')
                        return
                    # A returned yielded receipt with all slice callbacks
                    # already delivered is normal. If neither callback nor
                    # final report progressed since entering this invocation,
                    # fail closed instead of retrying an empty solver loop.
                    if st['turns']<=previous_turns:
                        raise ValueError('running campaign yielded without any completed work')
                    self._save(st)
        except KeyboardInterrupt:
            with self._control():
                st=self._load()
                self._claimable(st,token)
                self._halt(st,'paused','interrupted_worker')
        except Exception:
            traceback.print_exc()
            with self._control():
                st=self._load()
                if st['state'] in LIVE and st['token']==token:
                    self._halt(st,'failed','engine_failed')
            raise
        finally:
            os.close(fd)


def make_config(args):
    p = _canonical(Path(args.out).absolute(),exists=False)
    witness = _regular(Path(args.witness).absolute())
    binding = _regular(Path(args.binding).absolute())
    if not _hex(args.binding_sha256) or sha(binding)!=args.binding_sha256:
        raise ValueError('an independently retained exact source binding digest is required')
    source = REPO/MAP_REL
    report=witness.with_name('report.json')
    # Run the same full checked binding preflight as the engine, but no solve.
    from spatial_producer import preflight_spatial_parent
    preflight_spatial_parent(repo=REPO,witness=witness,map_path=source,margin=.05,rear_slip_limit=None,
        expected_contract=dict(binding=binding,binding_sha256=args.binding_sha256,policy_report=report))
    from autonomous_search import witness_shape
    count,_=witness_shape(witness)
    if type(args.minimum) is not int or not 30<=args.minimum<=count<=512:
        raise ValueError('requested count floor exceeds the pinned witness or is outside Practice limits')
    private=_canonical(Path(args.state_dir).absolute(),exists=False)
    if (private.is_relative_to(REPO) or REPO.is_relative_to(private)
            or any(t.is_relative_to(private) for t in (p,witness,binding,report))):
        raise ValueError('choose fresh external private session state')
    definition = dict(schema=SCHEMA,track='practice',engine=ENGINE,repo=str(REPO),state_dir=str(private),
                      witness=str(witness),witness_sha256=sha(witness),binding=str(binding),
                      binding_sha256=args.binding_sha256,minimum_packets=args.minimum,
                      code_sha256={k:sha(HERE/k) for k in CODE})
    write_json(p,definition,new=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    for op in ('status',*ACTIONS,'_worker'):
        s=sub.add_parser(op)
        s.add_argument('config',type=Path)
        if op=='_worker':
            s.add_argument('owner_fd',type=int)
            s.add_argument('token')
    setup=sub.add_parser('make-config')
    for argument in ('out','state-dir','witness','binding','binding-sha256'):
        setup.add_argument('--'+argument,required=True)
    setup.add_argument('--minimum',required=True,type=int)
    args=parser.parse_args()
    if args.operation=='make-config':
        make_config(args)
        return
    session=OptimizerSession(args.config)
    if args.operation=='_worker':
        session.worker(args.owner_fd,args.token)
    else:
        print(json.dumps(session.status() if args.operation=='status' else session.action(args.operation),
                         sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
