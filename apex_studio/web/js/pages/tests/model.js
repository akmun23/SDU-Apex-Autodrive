// Pure helpers for the test suites page: result chips, totals and the run-all sequence.

export const isFinished = (state) => state !== 'running' && state !== 'queued';

export function resultChip(result) {
  if (!result) return { tone: 'neutral', label: 'Never run' };
  const { state, counts } = result;
  if (state === 'running' || state === 'queued') return { tone: 'info', label: state === 'queued' ? 'Queued' : 'Running' };
  if (state === 'stopped') return { tone: 'warn', label: 'Stopped' };
  const bad = counts ? counts.failed + counts.errors : 0;
  if (state === 'failed') return { tone: 'bad', label: bad ? `${bad} failed` : `Failed (exit ${result.exit_code ?? '?'})` };
  return { tone: 'ok', label: counts ? `${counts.passed} passed${counts.skipped ? `, ${counts.skipped} skipped` : ''}` : 'Passed' };
}

export function totals(suites) {
  const count = (test) => suites.filter(test).length;
  return {
    suites: suites.length,
    passing: count(({ last }) => last?.state === 'succeeded'),
    failing: count(({ last }) => last?.state === 'failed'),
    running: count(({ running }) => running),
    never: count(({ last }) => !last),
    tests: suites.reduce((sum, { last }) => sum + (last?.counts?.total ?? 0), 0),
  };
}

export const runnable = (suites) => suites.filter(({ unavailable, running }) => !unavailable && !running);

// Run-all sequence: one suite at a time, optionally halting at the first suite that does not succeed.
export function startSequence(ids, stopOnFail) {
  return { current: ids[0] ?? null, queue: ids.slice(1), stopOnFail, results: [], skipped: 0 };
}

export function advance(sequence, state) {
  const results = [...sequence.results, { id: sequence.current, state }];
  const halted = sequence.stopOnFail && state !== 'succeeded';
  const [current = null, ...queue] = halted ? [] : sequence.queue;
  return { ...sequence, current, queue, results, skipped: halted ? sequence.queue.length : 0 };
}

export const sequenceSummary = ({ results, skipped }) => ({
  passed: results.filter(({ state }) => state === 'succeeded').length,
  failed: results.filter(({ state }) => state !== 'succeeded').length,
  skipped,
});
