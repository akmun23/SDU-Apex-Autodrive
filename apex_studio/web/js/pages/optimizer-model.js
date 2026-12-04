export const directions = [
  { value: 'clockwise', label: 'Clockwise' },
  { value: 'counterclockwise', label: 'Counterclockwise' },
];

export const phases = {
  ready: ['Prepared', 'info'],
  running: ['Running', 'ok'],
  pausing: ['Pausing', 'warn'],
  paused: ['Paused', 'warn'],
  finished: ['Finished', 'ok'],
  failed: ['Failed', 'bad'],
};

export const stages = {
  input_ready: 'Inputs prepared',
  starting: 'Worker startup',
  source_seed_validation: 'Source seed validation',
  centerline_and_geometry: 'Route geometry',
  periodic_bootstrap: 'Periodic lap bootstrap',
  adaptive_minimum_time_search: 'Adaptive minimum-time search',
  paused_at_checkpoint: 'Paused at checkpoint',
  interrupted: 'Worker interrupted',
  plateau: 'Reported plateau',
  search_domain_reached: 'Search boundary reached',
  no_validated_raceline: 'No verified raceline',
  engine_failed: 'Worker failed',
  seed_rejected: 'Source seed rejected',
  evidence_changed: 'Revision evidence changed',
  finished: 'Search finished',
  failed: 'Worker failed',
};

export const stageMessages = {
  input_ready: 'Inputs are frozen. Start begins the offline search.',
  starting: 'The worker is checking inputs and preparing the native kernel.',
  source_seed_validation: 'Replaying the seed against the selected map and source model.',
  centerline_and_geometry: 'Building starting geometry from the selected route.',
  periodic_bootstrap: 'Searching for a periodic command witness.',
  adaptive_minimum_time_search: 'Searching for faster independently verifiable laps.',
  paused_at_checkpoint: 'Resume continues from the saved checkpoint.',
  seed_rejected: 'The selected seed fails the source replay or route checks.',
  evidence_changed: 'The catalog cannot verify the revision evidence.',
  engine_failed: 'The worker reports a failure. See the worker log.',
};

export const outcomes = {
  budget_limit_reported: 'The engine reports a work limit. Optimality remains unproven.',
  interrupted_unknown: 'The attempt is interrupted and its outcome is unknown.',
  outcome_unverified: 'The search outcome has no independent verification.',
  no_validated_lap: 'The search reports no verified source-model lap.',
  configured_boundary: 'The configured search boundary is reached. Optimality remains unproven.',
};

export function pollDelay(phase) {
  return ['running', 'pausing'].includes(phase) ? 2000 : 10000;
}

export function prepareBody({ route, direction, seed }, status) {
  return { route_id: route, direction, seed_id: seed || null, expected_revision: status?.id ?? null };
}

export function practiceTargets(status) {
  return status?.practice_reference && status.direction === 'clockwise'
    ? [{ value: 4.825, label: '4.825 s' }, { value: 4.800, label: '4.800 s' }] : [];
}

export function routeLayers(routes, selected, direction) {
  const close = (values) => [...values, values[0]];
  const layers = routes.map(({ id, preview }, index) => ({
    name: `Route ${index + 1}`, color: index, width: id === selected ? 3 : 1.5,
    opacity: id === selected || !selected ? 1 : .55,
    x: close(preview.map(([x]) => x)), y: close(preview.map(([, y]) => y)),
  }));
  const points = routes.find(({ id }) => id === selected)?.preview ?? [];
  const step = direction === 'counterclockwise' ? -1 : 1;
  const markers = points.length ? [0, 1, 2].map((position) => {
    const index = Math.floor(points.length * position / 3);
    const [x, y] = points[index];
    const [endX, endY] = points[(index + step + points.length) % points.length];
    return { kind: 'car', x, y, yaw: Math.atan2(endY - y, endX - x) };
  }) : [];
  return { layers, markers };
}

export function lapSeries(history, elapsed) {
  const x = history.map(({ t }) => t);
  const y = history.map(({ lap_s }) => lap_s);
  if (y.length && elapsed > x.at(-1)) {
    x.push(elapsed);
    y.push(y.at(-1));
  }
  return { name: 'Best lap', mode: 'step', x, y };
}
