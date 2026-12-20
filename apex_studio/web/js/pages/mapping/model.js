import { preflightBlock } from '../../core/format.js';

export const STAGES = { starting: 'Building and starting the simulator', mapping: 'Driving the mapping lap',
  done: 'Lap complete', failed: 'Run failed' };
export const TONES = { starting: 'info', mapping: 'info', done: 'ok', failed: 'bad' };

export function startBlock({ preflight, active }) {
  if (active) return 'A mapping run is in progress.';
  return preflightBlock(preflight);
}

export const startBody = ({ track, runId }) => (runId.trim() ? { track, run_id: runId.trim() } : { track });

/** A name the Add map step accepts: the run's own name, cut to the 48 characters it allows. */
export const mapName = (runId) => runId.slice(0, 48);

export const importBody = (live, name, clockwise = false) => ({
  run_id: live.run_id, name: name.trim(), ...(clockwise ? { official_direction: 'clockwise' } : {}),
});

export function progressFacts(progress) {
  const cells = progress.map_size ? `${progress.map_size[0]} × ${progress.map_size[1]}` : '—';
  const number = (value, digits) => (Number.isFinite(value) ? value.toFixed(digits) : '—');
  return [['Distance', `${number(progress.distance_m, 1)} m`], ['Speed', `${number(progress.speed_mps, 2)} m/s`],
    ['Laps', Number.isFinite(progress.lap_count) ? String(progress.lap_count) : '—'],
    ['Collisions', Number.isFinite(progress.collisions) ? String(progress.collisions) : '—'], ['Map cells', cells]];
}
