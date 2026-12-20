import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { lapLabel } from '../../core/format.js';
import { nearestIndex } from '../../charts/decimate.js';
import { finiteRange } from '../../charts/scale.js';
import { mapView } from '../../map/mapview.js';
import { button, card } from '../../ui/primitives.js';
import { facts, lapChoices, loadInto, referenceData, referenceLayer, runApi, selectField, unavailable, withUnit } from './common.js';

const sources = [['map_pose', 'Estimated position (map)'], ['ground_truth', 'Simulator ground truth'], ['odom', 'Odometry'], ['ekf', 'Conditioned odometry (older runs)']];
const metrics = {
  speed: ['Speed', 'm/s', (data) => data.speed],
  e_y_m: ['Cross-track error magnitude', 'm', (data) => data.metrics?.e_y_m?.map(abs)],
  e_psi_rad: ['Heading error magnitude', 'rad', (data) => data.metrics?.e_psi_rad?.map(abs)],
  node_solve_ms: ['Solve time', 'ms', (data) => data.metrics?.node_solve_ms],
  physical_clearance_m: ['Physical clearance', 'mm', (data) => data.metrics?.physical_clearance_m?.map((v) => Number.isFinite(v) ? v * 1000 : null)],
};
const abs = (value) => Number.isFinite(value) ? Math.abs(value) : null;

function playback(data, layers, map, line, signal) {
  const compatible = data.frame === 'map';
  const pathName = data.source === 'ground_truth' ? 'Unity ground truth'
    : data.source === 'map_pose' ? 'Estimated path' : 'Odometry path';
  const baseLayers = compatible ? layers : [];
  const all = data.lap.map((_, i) => i);
  const geometry = (indices) => ({
    x: indices.map((i) => data.x[i]), y: indices.map((i) => data.y[i]),
    breakAt: indices.map((i, j) => j > 0 && (i - indices[j - 1] > 1 ||
      Math.hypot(data.x[i] - data.x[indices[j - 1]], data.y[i] - data.y[indices[j - 1]]) > 3)),
  });
  const full = geometry(all);
  const view = mapView({ map: compatible ? map : null, layers: [...baseLayers, full], signal,
    title: 'Trajectory replay', cropToTrack: true });
  const readout = h('div');
  let indices, times, path, activeLap;
  let speed = 1, playing = false, i = 0, clock, latest, frame;
  const scrub = h('input', { type: 'range', min: 0, value: 0, 'aria-label': 'Replay position',
    oninput: () => { pause(); seek(Number(scrub.value)); } });
  const play = button({ label: 'Play', variant: 'primary', size: 'small', onclick: () => playing ? pause() : start() });
  function seek(index, updateClock = true) {
    i = Math.max(0, Math.min(times.length - 1, index));
    if (updateClock) clock = times[i];
    const n = indices[i];
    const { x, y, yaw, t_s, lap, speed: vehicleSpeed, metrics: values } = data;
    scrub.value = i;
    scrub.setAttribute('aria-valuetext', withUnit(t_s[n], 'seconds'));
    view.setMarkers([{ x: x[n], y: y[n], yaw: yaw[n], kind: 'car' }]);
    readout.replaceChildren(facts([
      ['Recorder time', withUnit(t_s[n], 's')], ['Lap', lap[n] || '—'],
      ['Speed', withUnit(vehicleSpeed[n], 'm/s', 2)], ['Target', withUnit(values?.target_u_mps?.[n], 'm/s', 2)],
      ['MPC-reported cross-track error', withUnit(values?.e_y_m?.[n], 'm')], ['MPC-reported heading error', withUnit(values?.e_psi_rad?.[n], 'rad')],
      ['Solve time', withUnit(values?.node_solve_ms?.[n], 'ms', 2)], ['Pose frame', data.frame || '—'],
    ]));
  }
  function pause() {
    playing = false;
    latest = undefined;
    cancelAnimationFrame(frame);
    play.querySelector('span').textContent = 'Play';
  }
  function advance(now) {
    if (!playing) return;
    const end = times.at(-1);
    if (latest != null) clock = Math.min(end, clock + (now - latest) / 1000 * speed);
    latest = now;
    const finished = clock >= end;
    // At the end, show the final sample even if several share its timestamp.
    const next = finished ? times.length - 1 : nearestIndex(times, clock);
    if (next !== i) seek(next, false);
    if (finished) pause();
    else frame = requestAnimationFrame(advance);
  }
  function start() {
    if (times.length < 2) return;
    if (i === times.length - 1 || clock >= times.at(-1)) seek(0);
    playing = true;
    play.querySelector('span').textContent = 'Pause';
    frame = requestAnimationFrame(advance);
  }
  function update(lap, metric) {
    const changedLap = lap !== activeLap;
    if (changedLap) {
      pause();
      activeLap = lap;
      indices = lap === 'all' ? all : all.filter((i) => data.lap[i] === Number(lap));
      times = indices.map((i) => data.t_s[i]);
      scrub.max = times.length - 1;
      path = lap === 'all' ? full : geometry(indices);
    }
    const [label, unit, readValues] = metrics[metric];
    const values = readValues(data);
    const readings = values && indices.map((i) => values[i]);
    const name = lap === 'all' ? pathName : `${pathName} · ${lapLabel(Number(lap))}`;
    const highlight = { ...path, name: readings?.some(Number.isFinite) ? `${name} · ${label}` : name, unit,
      color: 2, width: lap === 'all' ? 3 : 4, values: readings,
      domain: metric === 'speed' ? data.speed_domain : values && finiteRange(values),
      domainNote: metric === 'speed' ? 'Speed colours span the 2nd–98th percentile across the recording.' : null };
    const context = lap === 'all' ? [] : [{ ...full, name: pathName, color: 2, opacity: 0.3 }];
    view.setLayers([...baseLayers, ...context, highlight]);
    if (changedLap) seek(0);
  }
  signal.addEventListener('abort', pause, { once: true });
  const controls = h('div', { class: 'trajectory-controls' },
    h('div', { class: 'run-toolbar' }, play, scrub,
      selectField('Playback speed', [['1', '1×'], ['2', '2×'], ['4', '4×']], (value) => { speed = Number(value); })),
    !compatible && line ? h('p', { class: 'secondary' },
      `Showing positions in ${data.frame || 'the recorded frame'}. The map-frame raceline is shown separately.`) : null);
  const el = h('div', { class: 'run-stack', tabindex: 0, 'aria-label': 'Replay. Space plays or pauses. Left and right step.',
    onkeydown: (event) => {
      if (event.target !== event.currentTarget && !event.target.matches('canvas')) return;
      if (event.key === ' ') playing ? pause() : start();
      else if (['ArrowLeft', 'ArrowRight'].includes(event.key) && event.target === event.currentTarget) {
        pause(); seek(i + (event.key === 'ArrowRight' ? 1 : -1));
      } else return;
      event.preventDefault();
    },
  }, view.el, controls, !line ? h('p', { class: 'secondary' }, 'Recorded raceline unavailable. Showing the driving path only.') : null,
  card({ title: 'Replay sample', body: readout }),
  !compatible && line ? mapView({ map, layers, signal, title: 'Reference raceline' }).el : null);
  return { el, update };
}

export function trajectory(run, signal) {
  const panel = h('div');
  const readout = h('span');
  const lapControl = h('div');
  let source = 'map_pose', lap = 'all', metric = 'speed', active, replay;
  const reference = referenceData(run, signal).catch(() => ({}));
  function lapsFor(recorded = run.laps.map(({ lap }) => lap)) {
    const seen = new Set(recorded.filter((lap) => lap > 0));
    const rows = [...seen].sort((a, b) => a - b).map((lap) => ({ lap, warmup: lap === 1 }));
    if (lap !== 'all' && !seen.has(Number(lap))) lap = 'all';
    lapControl.replaceChildren(selectField('Lap', lapChoices(rows), (value) => { lap = value; replay?.update(lap, metric); }, lap));
  }
  lapsFor();
  function load() {
    active?.abort();
    replay = null;
    active = new AbortController();
    const scope = AbortSignal.any([signal, active.signal]);
    return loadInto(panel, Promise.all([
      api.get(runApi(run.id, '/path', { source, max_points: 4000 }), { signal: scope }), reference,
    ]), ([data, { map, line }]) => {
      lapsFor(data.lap);
      readout.textContent = data.frame === 'map' && !map ? 'Map coordinates · no verified map background'
        : data.frame ? `Frame ${data.frame}` : '';
      if (!data.x.length) return card({ body: unavailable('No recorded poses', 'Choose a different pose source.') });
      replay = playback(data, line ? [referenceLayer(line)] : [], map, line, scope);
      replay.update(lap, metric);
      return replay.el;
    }, scope, 'Trajectory unavailable');
  }
  const el = h('div', { class: 'run-stack' }, h('div', { class: 'run-toolbar surface' },
    selectField('Pose source', sources, (value) => { source = value; load(); }),
    lapControl,
    selectField('Colour by', Object.keys(metrics).map((key) => [key, metrics[key][0]]), (value) => { metric = value; replay?.update(lap, metric); }),
    h('span', { class: 'secondary', role: 'status' }, readout)), panel);
  el.ready = load();
  return el;
}
