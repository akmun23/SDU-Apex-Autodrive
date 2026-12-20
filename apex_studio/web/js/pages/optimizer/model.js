const reasons = {
  'search budget': 'The wall-clock budget ran out.',
  'search budget reserve': 'The search stopped before another attempt to reserve time for final verification.',
  'smallest literal cut exhausted': 'The search reached the smallest possible time cut of 1 ms.',
  'no admissible initial lap': 'No initial lap passed the checks within the attempted range.',
  'tested portfolio and smaller cuts exhausted': 'The speed and clearance portfolio and the smaller time cuts all produced no further verified lap. This is not a lap-time bound.',
  'tested portfolio exhausted': 'Every tested speed and clearance candidate has been tried. This is not a lap-time bound.',
  'outer budget censored margin attempt': 'The wall-clock budget cut off a clearance attempt at the fastest verified lap. Feasibility of more clearance is open.',
  'search budget exhausted during portfolio': 'The wall-clock budget ran out while trying speed and clearance candidates at the fastest verified lap.',
  'user interrupted': 'The search was stopped. Verified witnesses were kept.',
  'search error': 'The optimizer reported an error.',
};

export const phaseLabels = {
  starting: 'Preparing', searching: 'Searching', finished: 'Finished', failed: 'Failed',
  stopped: 'Stopped', unknown: 'No summary',
};

export function describeSearch(run) {
  if (run.stop === 'search error') {
    const rejection = run.resume_source && !run.baseline && run.failure?.includes('identity mismatch');
    return [rejection ? 'Witness rejected. Use the same map, directed route and model build, including compiler.'
      : reasons[run.stop], run.failure].filter(Boolean).join(' ');
  }
  if (run.stop) return Object.hasOwn(reasons, run.stop) ? reasons[run.stop] : run.stop;
  if (run.phase === 'starting') return run.resume_source
    ? 'Building the vehicle model and preparing to replay the witness.'
    : 'Building the vehicle model and proposing a lap.';
  if (run.phase === 'searching') return 'Searching for faster laps and checking candidates by 1 ms replay.';
  if (run.phase === 'failed') return 'The job failed without a summary. Check the job log.';
  if (run.phase === 'stopped') return 'The job stopped without a summary.';
  return 'No summary or Studio job record. Process state is unknown.';
}

export function searchDelay(runs) {
  return runs.some((run) => ['starting', 'searching'].includes(run.phase)) ? 2000 : 10000;
}

export function lapProgress({ baseline, candidates, proof_updates = [] }) {
  const verified = candidates.filter((row) => row.verified);
  let best = Infinity;
  const points = [baseline, ...verified, ...proof_updates.filter((row) => row.kind === 'verified_speed' || row.kind === 'verified_direct_sidecar')]
    .filter((row) => row?.verified && Number.isFinite(row.paid_s) && Number.isFinite(row.lap_s))
    .sort((a, b) => a.paid_s - b.paid_s || a.lap_s - b.lap_s)
    .filter((row) => row.lap_s < best && (best = row.lap_s))
    .map((row) => ({ x: row.paid_s, y: row.lap_s }));
  return {
    count: `${verified.length} / ${candidates.length}`, points,
    series: { name: 'Verified', mode: 'step', x: points.map((p) => p.x), y: points.map((p) => p.y) },
  };
}

export const fixed = (value, places = 3) => Number.isFinite(value) ? value.toFixed(places) : '—';
export const margin = (value) => (value > 0 ? '+' : '') + fixed(value, 3);
export const verifiedWitnesses = (run) => run.witnesses.filter((row) => row.verified)
  .sort((a, b) => Math.round(a.lap_s * 1000) - Math.round(b.lap_s * 1000) || b.extra_mm - a.extra_mm);

const targetText = (ms) => Number.isFinite(ms) ? ` for ${fixed(ms / 1000)} s` : '';

export function workStatus(run) {
  if (run.log_limited || run.stop || !['starting', 'searching', 'unknown'].includes(run.phase)
    || ['failed', 'stopped', 'succeeded'].includes(run.job_state)) return [];
  const qualifier = run.phase === 'unknown' ? 'Last recorded: ' : '';
  const rows = [];
  if (run.foreground) {
    const action = { preparing: 'preparing', projecting: 'solving', verifying: 'verifying' }[run.foreground.stage];
    rows.push(`${qualifier}Main search${targetText(run.foreground.target_ms)}${action ? ` · ${action}` : ''}`);
  }
  if (run.sidecar?.active) rows.push(`${qualifier}Parallel search${targetText(run.sidecar.target_ms)}`);
  if (!rows.length && run.note?.phase) {
    const phase = {
      speed: 'Looking for a shorter lap', margin: 'Looking for more wall clearance',
      portfolio: 'Trying different ways to improve speed or clearance',
      redirect: 'Changing search strategy',
    }[run.note.phase];
    if (phase) rows.push(qualifier + phase);
  }
  return rows;
}

export function improvement(initial, best) {
  if (!initial || !best) return null;
  const timeMs = Math.round((initial.lap_s - best.lap_s) * 1e3);
  const extraMm = Math.round((best.extra_mm - initial.extra_mm) * 1e3) / 1e3;
  return { timeMs: timeMs || 0, extraMm: extraMm || 0 };
}

export function recentAttempts(run, limit = 5) {
  return [
    ...run.candidates.map((row) => ({...row, lane: 'Main search'})),
    ...(run.proof_updates ?? []).map((row) => ({
      ...row, lane: row.kind === 'verified_direct_sidecar' ? 'Parallel search' : ['verified_margin', 'verified_distributed_margin'].includes(row.kind) ? 'Clearance search' : 'Alternative search',
    })),
  ].sort((a, b) => (b.paid_s ?? -Infinity) - (a.paid_s ?? -Infinity)).slice(0, limit);
}

/** The witness whose line is drawn: the user's pick while it is still verified, else the best verified one. */
export function shownWitness(run, picked) {
  const rows = verifiedWitnesses(run);
  return rows.find((row) => row.witness === picked) ?? rows.find((row) => row.witness === run.best?.witness) ?? null;
}

export const exportBody = (row, map, direction) => ({
  witness: row.witness, witness_sha: row.witness_sha, ...(map ? { map_id: map, direction } : {}),
});

export const COUNTERCLOCKWISE_MAP = 'competition';

export const lineUrl = (run, row) =>
  `/api/optimizer/${encodeURIComponent(run)}/line/${encodeURIComponent(row.witness)}?sha=${row.witness_sha}`;

export const seedKey = (seed) => `${seed.run}/${seed.witness}/${seed.witness_sha}`;

export function seedLabel(seed) {
  return `${fixed(seed.lap_s)} s · ${margin(seed.extra_mm)} mm · search ${seed.run.slice(0, 8)}`;
}

export const SEED_CHOICES = 5;

/** The fastest verified witnesses searched on this map in this direction, plus the one already picked. */
export function seedChoices(seeds, map, direction, keep) {
  const fits = seeds.filter((s) => s.map_id === map && (s.direction ?? 'clockwise') === direction)
    .sort((a, b) => a.lap_s - b.lap_s);
  const shown = fits.slice(0, SEED_CHOICES);
  const picked = fits.find((s) => seedKey(s) === keep);
  return picked && !shown.includes(picked) ? [...shown, picked] : shown;
}

export function startBody(map, budget, seed, workers = 1, direction = 'clockwise') {
  if (!map) throw new Error('Choose a map from Maps & lines.');
  if (!Number.isFinite(budget) || budget < 1) throw new Error('Choose a budget of at least 1 second.');
  if (!Number.isInteger(workers) || workers < 1 || workers > 16) throw new Error('Choose 1–16 workers.');
  if (direction === 'counterclockwise' && map !== COUNTERCLOCKWISE_MAP) throw new Error('Only the Competition map has a counterclockwise route.');
  const body = { map_id: map, budget_s: budget, direction, workers };
  if (seed) {
    const { run, witness, witness_sha } = seed;
    body.resume = { run, witness, witness_sha };
  }
  return body;
}
