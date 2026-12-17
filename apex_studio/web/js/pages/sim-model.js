export const LAPS = { min: 2, max: 50 };
export const PRESETS = [['Quick check', 4], ['Standard', 6], ['Scored run', 11]];
export const LOGS = [['watcher', 'Watcher'], ['controller', 'Controller'], ['simulator', 'Simulator'],
  ['recorder', 'Recorder'], ['runner', 'Runner']];

const number = (value) => (value === '' || value == null ? Number.NaN : Number(value));

export function requestBody(form) {
  const body = {
    track: form.track, total_laps: number(form.laps), wall_timeout_s: number(form.timeout),
    advanced: {
      native_tuning: form.native, lto: form.lto, horizon: number(form.horizon), cpu_isolation: form.isolation,
      sensor_delay_ms: number(form.sensorDelay), sensor_min_age_ms: number(form.sensorAge),
      actuator_delay_ms: number(form.actuatorDelay),
    },
  };
  if (form.raceline) body.raceline_id = form.raceline;
  if (form.overlay) body.overlay_id = form.overlay;
  if (form.runId.trim()) body.run_id = form.runId.trim();
  return body;
}

export function startBlock({ preflight, planError, active }) {
  if (active) return 'A trial is running.';
  if (!preflight) return 'Checking the host…';
  const failed = preflight.checks.filter(({ status }) => status !== 'ok');
  if (failed.length) {
    return `${failed.length === 1 ? '1 pre-flight check needs' : `${failed.length} pre-flight checks need`} attention: ${failed[0].label}.`;
  }
  return planError || null;
}

export const RACELINE_CHOICES = 5;

/** Every raceline placed on this track: the track reference first, then the fastest. */
export function trackRacelines(options, track) {
  const time = (item) => (Number.isFinite(item.lap_time_s) ? item.lap_time_s : Infinity);
  return options.racelines
    .filter((item) => item.map_id === track)
    .sort((a, b) => (b.id === track) - (a.id === track) || time(a) - time(b) || a.name.localeCompare(b.name));
}

/** The reference, the few fastest lines on this track and the one already chosen. */
export function racelineOptions(options, track, keep) {
  const lines = trackRacelines(options, track);
  const shown = lines.filter((item, index) => index < 1 + RACELINE_CHOICES || item.id === keep);
  return shown.map((item) => ({
    value: item.id,
    label: `${item.name} · ${Number.isFinite(item.lap_time_s) ? `${item.lap_time_s.toFixed(3)} s` : 'no lap time'}`,
  }));
}

export function lapChips(laps, reference) {
  const scored = laps.filter(({ warmup }) => !warmup).map(({ time_s: time }) => time);
  const best = scored.length ? Math.min(...scored) : null;
  return laps.map(({ lap, time_s: time, warmup }) => ({
    lap, time, warmup, best: !warmup && time === best,
    delta: !warmup && Number.isFinite(reference) ? time - reference : null,
  }));
}

export function clock(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

export function planText(plan) {
  const environment = Object.entries(plan.env_summary).filter(([, value]) => value !== '').map(([key, value]) => `${key}=${value}`);
  return [...environment, plan.argv_summary].join('\n');
}

/** Closed-line silhouette of a raceline in map orientation (y up), as an SVG view box and polyline. */
export function outline(x, y, points = 240) {
  const stride = Math.max(1, Math.floor(x.length / points));
  const picks = Array.from({ length: Math.ceil(x.length / stride) }, (_, index) => index * stride);
  const xs = picks.map((index) => x[index]);
  const ys = picks.map((index) => -y[index]);
  const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pad = Math.max(right - left, bottom - top) * 0.06;
  return {
    box: [left - pad, top - pad, right - left + 2 * pad, bottom - top + 2 * pad].map((value) => +value.toFixed(3)).join(' '),
    points: xs.map((value, index) => `${value.toFixed(3)},${ys[index].toFixed(3)}`).join(' '),
  };
}
