import assert from 'node:assert/strict';
import test from 'node:test';
import { lapBarData, lapBars, progressBars } from '../js/charts/bars.js';
import { lineChart, tip } from '../js/charts/chart.js';
import { speedRamp, diverging, lapRamp, seriesColor } from '../js/charts/colors.js';
import { decimate, nearestIndex } from '../js/charts/decimate.js';
import { bins } from '../js/charts/histogram.js';
import { durationText, durationTicks, extent, linear, niceTicks } from '../js/charts/scale.js';
import { categories } from '../js/charts/strip.js';
import { syncCursor } from '../js/charts/sync.js';
import { mapView } from '../js/map/mapview.js';
import { fitBounds, pixelToWorld, project, trackViewport, unproject, worldToPixel, zoomAt } from '../js/map/transform.js';
import { lapDisplay, lapOverlay, startupCeiling, startupCycle, statusBreakdown } from '../js/pages/runs/series.js';

test('linear units, nice ticks and recorder duration format', () => {
  const scale = linear([-2, 3], [40, 20]);
  assert.equal(scale(-2), 40);
  assert.equal(scale.invert(20), 3);
  assert.deepEqual(extent([null, -4, 3, Infinity]), [-4, 3]);
  assert.deepEqual(extent([0, 0]), [-1, 1]);
  assert.deepEqual(niceTicks([-0.8, 1.3]), [-0.5, 0, 0.5, 1]);
  assert.deepEqual(durationTicks([0, 90]), [0, 20, 40, 60, 80]);
  assert.equal(durationText(139), '2:19');
});

test('pixel buckets preserve extrema, chronology, gap and endpoints', () => {
  const x = Array.from({ length: 7200 }, (_, i) => i);
  const y = x.map(() => 4);
  y[108] = 90;
  y[113] = -26;
  y[212] = null;
  const kept = decimate(x, y, (value) => value / 200);
  assert.equal(kept[0], 0);
  assert.equal(kept.at(-1), 7199);
  assert.ok([108, 113, 212].every((index) => kept.includes(index)));
  assert.ok(kept.every((index, i) => i === 0 || index > kept[i - 1]));
  assert.ok(kept.length < 100);
  assert.equal(nearestIndex([null, 8, 4], 5), 2);
});

test('histogram includes top edge and drops null samples', () => {
  assert.deepEqual(bins([0, 1, 1, 2, null], 2), [{ from: 0, to: 1, count: 1 }, { from: 1, to: 2, count: 3 }]);
  assert.deepEqual(bins([]), []);
  assert.equal(bins([5, 5], 2).reduce((sum, bin) => sum + bin.count, 0), 2);
  assert.deepEqual(categories(['beta', 'alpha', 'beta']), ['alpha', 'beta']);
  assert.deepEqual(categories(Array.from({ length: 9 }, (_, i) => String(i))), ['0', '1', '2', '3', '4', '5', '6', 'Other']);
});

test('color ramps follow the theme and categorical colors stop at eight', () => {
  assert.equal(speedRamp(0, 'dark'), '#1757ac');
  assert.equal(speedRamp(1, 'dark'), '#cce3fd');
  assert.equal(speedRamp(0, 'light'), '#84b9f3');
  assert.equal(speedRamp(1, 'light'), '#0e3d7e');
  assert.equal(diverging(0.5), '#383838');
  assert.equal(diverging(0.5, 'light'), '#efefef');
  const css = { getPropertyValue: (key) => ' ' + key + ' ' };
  assert.equal(seriesColor(7, css), '--s8');
  assert.equal(seriesColor(8, css), undefined);
});

test('map transforms account for top-left pixels, yaw and zoom anchor', () => {
  const map = { resolution: 0.125, origin: [-7, 5, Math.PI / 2], height_px: 200 };
  const world = pixelToWorld(38, 67, map);
  assert.ok(world.every((value, i) => Math.abs(value - [-23.625, 9.75][i]) < 1e-10));
  assert.ok(worldToPixel(...world, map).every((value, i) => Math.abs(value - [38, 67][i]) < 1e-10));
  const view = fitBounds([-10, -5, 20, 15], 801, 433);
  const at = project(6, -2, view, 801, 433);
  const restored = unproject(...at, view, 801, 433);
  const zoomed = zoomAt(view, 1.5, at, 801, 433);
  assert.ok(restored.every((value, i) => Math.abs(value - [6, -2][i]) < 1e-10));
  assert.ok(project(...restored, zoomed, 801, 433).every((value, i) => Math.abs(value - at[i]) < 1e-10));
});

test('shared cursor updates siblings and subscriptions are removable', () => {
  const chart = () => ({
    events: [], setCursor(value) { this.events.push(value); },
    onCursor(fn) { this.notify = fn; return () => { delete this.notify; }; },
  });
  const a = chart(), b = chart();
  const close = syncCursor([a, b]);
  a.notify(4.12); b.notify(null);
  assert.deepEqual(a.events, [null]);
  assert.deepEqual(b.events, [4.12]);
  close();
  assert.equal(a.notify, undefined);
});

test('lap bars use a padded baseline and label warm-up, best and values', () => {
  const laps = [
    { lap: 1, time_s: 5.751, warmup: true },
    { lap: 2, time_s: 4.802 },
    { lap: 3, time_s: 4.83 },
    { lap: 4, time_s: null },
  ];
  const { marks, domain, caption } = lapBarData(laps, 4.8, 2);
  assert.deepEqual(domain.map((value) => value.toFixed(3)), ['4.780', '4.860']);
  assert.ok(marks[0].value > domain[1]);
  assert.match(caption, /Axis starts at 4\.780 s/);
  assert.deepEqual(marks.map(({ label, valueLabel, color }) => [label, valueLabel, color]), [
    ['Lap 1 · Warm-up', '5.751', null], ['Lap 2 · Best', '4.802', 1], ['Lap 3', '4.830', 0],
  ]);
  assert.deepEqual(lapBarData([{ lap: 1, time_s: 4.8 }], null).domain, [4.78, 4.83]);
  const warmupOnly = lapBarData([{ lap: 1, time_s: 5.751, warmup: true }], null);
  assert.ok(warmupOnly.domain[0] < 5.751 && warmupOnly.domain[1] > 5.751);
  assert.deepEqual(lapBarData([], 4.8).marks, []);
});

test('lap status ranks counts and uses all recorded statuses for the dominant share', () => {
  assert.deepEqual(statusBreakdown({ rejected: 2, accepted_feasible: 75, raced: 23, empty: 0 }), {
    entries: [['accepted_feasible', 75], ['raced', 23], ['rejected', 2]], share: 75,
  });
  assert.deepEqual(statusBreakdown(null), { entries: [], share: null });
});

test('lap overlays align cumulative progress and assign the ramp in lap order', () => {
  const data = { warmup_lap: 1, laps: [
    { lap: 3, x: [300, 305] }, { lap: 0, x: [5] }, { lap: 5, x: [500, 504] },
    { lap: 2, x: [200, 202] }, { lap: 1, x: [null, 100, 103] },
  ] };
  const times = [{ lap: 1, warmup: true, time_s: 4 }, { lap: 2, time_s: 5 },
    { lap: 3, time_s: 4.8 }, { lap: 5, time_s: 4.9 }];
  const laps = lapOverlay(data, times);
  assert.deepEqual(laps.map(({ lap, x, ramp }) => [lap, x, ramp]), [
    [1, [null, 0, 3], undefined], [2, [0, 2], 0], [3, [0, 5], 0.5], [5, [0, 4], 1],
  ]);
  assert.equal(laps[0].muted && laps[0].dash, true);
  assert.equal(laps[2].width, 2.5);
  assert.equal(lapRamp(0, 'dark'), '#cce3fd');
  assert.equal(lapRamp(1, 'dark'), '#1757ac');
  assert.equal(lapRamp(0, 'light'), '#84b9f3');
  assert.equal(lapRamp(1, 'light'), '#0e3d7e');
  const comparison = lapOverlay(data, times, '5');
  assert.deepEqual(comparison.map(({ lap, color }) => [lap, color]), [[3, 0], [5, 1]]);
  assert.deepEqual(lapOverlay(data, times, '3').map(({ lap }) => lap), [3]);
  assert.deepEqual(data.laps[1].x, [5]);
});

test('solver ceiling is 1.25 times steady p99 when the startup sample exceeds it', () => {
  const timing = { laps: [
    { x: [20, 21], values: { node_solve_ms: [17, 18] } },
    { x: [0, 1, 2, 3], values: { node_solve_ms: [null, 0, 329, 15] } },
  ] };
  assert.equal(startupCycle(timing), 2);
  const domain = [0, 1, 2, 3, 4];
  assert.ok(Math.abs(startupCeiling([{ x: domain, y: [null, null, 329, 16, 20] }], 2) - 24.95) < 1e-10);
  assert.equal(startupCeiling([{ x: domain, y: [null, null, 22, 16, 20] }], 2), undefined);
  assert.equal(startupCeiling([{ x: [5, 6, 7], cycleTime: [2, 3, 4], y: [49, 8, 8] }], 2), 10);
  assert.equal(startupCeiling([{ x: [2], y: [49] }], 2), undefined);
});

test('track crop fits both paths with six percent margin and turns portrait tracks', () => {
  const { bounds, rotated, aspectRatio } = trackViewport([
    { x: [0, 4], y: [0, 10] }, { x: [6, 100], y: [15, null] },
  ]);
  assert.equal(rotated, true);
  assert.equal(aspectRatio, 2.5);
  assert.deepEqual(bounds.map((value) => Number(value.toFixed(2))), [-15.9, -0.36, 0.9, 6.36]);
  const camera = fitBounds(bounds, 1000, 400, 0);
  assert.ok(Math.abs(project(-15.9, -0.36, camera, 1000, 400)[0]) < 1e-10);
  assert.equal(trackViewport([{ x: [10], y: [null] }]), null);
});

test('canvas charts render capped bars, distance ranges and separate legend readings', (t) => {
  const frames = [];
  const drawFrames = () => frames.splice(0).forEach((draw) => draw());
  const labels = [], fills = [], dashes = [], bands = [];
  const context = new Proxy({
    measureText: (value) => ({ width: value.length * 6 }),
    fillText: (...args) => labels.push(args),
    roundRect: (...args) => fills.push(args),
    fillRect: (...args) => bands.push(args),
    setLineDash: (dash) => dashes.push(dash),
  }, { get: (target, key) => target[key] ?? (() => {}) });
  class Element {
    constructor(tag) {
      this.tag = tag;
      this.children = [];
      this.dataset = {};
      this.attributes = {};
      this.style = { setProperty() {} };
      this.clientWidth = 500;
      this.clientHeight = 250;
    }
    setAttribute(key, value) { this.attributes[key] = value; }
    addEventListener(name, callback) { this[name] = callback; }
    append(...items) { this.children.push(...items.map((item) => item instanceof Element ? item : String(item))); }
    replaceChildren(...items) { this.children = []; this.append(...items); }
    getContext() { return context; }
    getBoundingClientRect() { return { width: 500, height: 250 }; }
  }
  const globals = {
    Node: Element,
    document: { createElement: (tag) => new Element(tag), documentElement: new Element('html') },
    window: { devicePixelRatio: 1 },
    requestAnimationFrame: (fn) => frames.push(fn),
    cancelAnimationFrame() {},
    ResizeObserver: class { observe() {} },
    MutationObserver: class { observe() {} },
    getComputedStyle: () => ({ getPropertyValue: () => '#fff' }),
  };
  for (const [key, value] of Object.entries(globals)) {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => descriptor ? Object.defineProperty(globalThis, key, descriptor) : delete globalThis[key]);
  }

  let hovered;
  const map = mapView({ onHover: (layer, i) => { hovered = layer ? [layer.name, i] : null; }, layers: [
    { name: 'Driven speed', x: [0, 1], y: [0, 1], values: [0.0008, 13.79], domain: [2.4727, 9.24588],
      unit: 'm/s', domainNote: '2nd–98th percentile', readout: () => ['s  0.00 m'] },
    { name: 'Reference', x: [0, 1], y: [1, 0], closed: true, dash: [8, 4] },
  ] });
  drawFrames();
  const legend = map.el.children.at(-1);
  assert.deepEqual(legend.children.map((entry) => entry.tag), ['span', 'span']);
  const [name, scale] = legend.children[0].children;
  assert.equal(name.children[0], 'Driven speed');
  assert.deepEqual([scale.children[0].children[0], scale.children[2].children[0]], ['2.47\u2009m/s', '9.25\u2009m/s']);
  assert.equal(legend.children[0].attributes.title, '2nd–98th percentile');
  assert.ok(dashes.some(([first, second]) => first === 8 && second === 4));
  const [canvas, hover] = map.el.children[1].children;
  hover.parentElement = map.el.children[1];
  map.focusBounds([0, 0, 4, 2]);
  map.setMarkers([{ kind: 'corner', x: 1, y: 1, label: 'H1', hairpin: true }]);
  drawFrames();
  assert.ok(labels.some(([label]) => label === 'H1'));
  canvas.pointermove({ offsetX: 48, offsetY: 226 });
  assert.deepEqual(hovered, ['Driven speed', 0]);
  assert.equal(hover.children[1].children[0], 's  0.00 m');
  canvas.pointerleave();
  assert.equal(hovered, null);

  const tooltip = new Element('div');
  tooltip.parentElement = new Element('div');
  tooltip.offsetWidth = 100;
  tooltip.offsetHeight = 45;
  tip(tooltip, 100, 40, 'Lap readings', ['Lap 2', 'Lap 3']);
  assert.deepEqual(tooltip.children.map((entry) => entry.tag), ['strong', 'div', 'div']);
  assert.equal(tooltip.children.at(-1).children[0], 'Lap 3');

  const chart = lineChart({ title: 'Solve time', unit: 'ms', yCeiling: 25, regions: [[0, 0.5]],
    series: [{ name: 'Solve', x: [0, 1, 2], y: [18, 329, 20] }] });
  chart.tooltip.parentElement = tooltip.parentElement;
  drawFrames();
  assert.deepEqual(bands.at(-1), [56, 15, 90.5, 208]);
  chart.setHighlight({ x: 1, regions: [[0.5, 1.5]] });
  drawFrames();
  assert.deepEqual(bands.at(-1), [146.5, 15, 181, 208]);
  chart.canvas.pointermove({ offsetX: 237, offsetY: 19 });
  assert.equal(chart.tooltip.children.at(-1).children[0], 'Solve  329 ms · Above scale');
  chart.setYCeiling(undefined);
  assert.equal(chart.el.children.find((entry) => entry.tag === 'p').hidden, true);
  drawFrames();

  const laps = [{ lap: 1, time_s: 5.751, warmup: true }, { lap: 2, time_s: 4.81 }];
  const bars = lapBars({ laps, reference: 4.8, best: 2 });
  drawFrames();
  assert.equal(bars.el.children[0].children[1].children[0].children[0], 'Reference 4.800 s');
  assert.ok(!labels.some(([text]) => String(text).includes('Reference')));
  assert.ok(labels.some(([text, , y]) => text === '5.751' && y === 7));
  assert.equal(fills.at(-2)[1], 15);
  assert.ok(dashes.some((dash) => dash.length === 2));

  const progress = progressBars({ title: 'Gate p95 by progress', unit: 'ms', domain: [19.964, 20.603],
    samples: [{ start_m: 0, end_m: 1.5, value: 19.964 }, { start_m: 1.5, end_m: 3, value: null },
      { start_m: 3, end_m: 4.5, value: 20.603 }] });
  progress.tooltip.parentElement = tooltip.parentElement;
  drawFrames();
  progress.canvas.keydown({ key: 'ArrowRight', preventDefault() {} });
  assert.equal(progress.tooltip.children[0].children[0], '0–1.5\u2009m');
  assert.equal(progress.tooltip.children[1].children[0], '19.964 ms');
  assert.ok(!progress.el.children.some((entry) => entry.attributes?.class === 'chart-legend'));

  const data = { warmup_lap: 1, laps: [{ lap: 2, x: [30, 34], cycleTime: [1, 2] }] };
  let changes = 0;
  const display = lapDisplay(() => { changes++; });
  const [overlay, continuous] = display.el.children;
  assert.deepEqual(display.overlays(data, laps)[0].x, [0, 4]);
  assert.deepEqual(display.overlays(data, laps)[0].cycleTime, [1, 2]);
  continuous.click({ currentTarget: continuous });
  assert.deepEqual(display.overlays(data, laps), []);
  overlay.click({ currentTarget: overlay });
  assert.equal(display.overlays(data, laps).length, 1);
  assert.equal(changes, 2);
});
