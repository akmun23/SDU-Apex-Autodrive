import assert from 'node:assert/strict';
import test from 'node:test';
import { lapRamp } from '../js/charts/colors.js';
import { decimate, nearestIndex } from '../js/charts/decimate.js';
import { ApiError, api } from '../js/core/api.js';
import { ansiStripper, lapLabel } from '../js/core/format.js';
import { splitLines, tokenize } from '../js/core/highlight.js';
import { imageSource, resolveLink } from '../js/core/markdown.js';
import { matchRoute } from '../js/core/router.js';
import { mapView } from '../js/map/mapview.js';
import { fitBounds, pixelToWorld, project, unproject, zoomAt } from '../js/map/transform.js';
import { startBlock as mappingStartBlock } from '../js/pages/mapping/model.js';
import { brakeRegions, comparisonSeries, detailHref, mapForLine, prepareLine, profileSeries, selectLine, selectedIds } from '../js/pages/maps/model.js';
import { improvement, recentAttempts, workStatus, lapProgress, seedChoices, seedKey, seedLabel, startBody } from '../js/pages/optimizer/model.js';
import { changedValues, nameError } from '../js/pages/params/model.js';
import { lapBarData } from '../js/charts/bars.js';
import { lapChoices } from '../js/pages/runs/common.js';
import { lapOverlay } from '../js/pages/runs/series.js';
import { racelineOptions, requestBody, startBlock as simStartBlock, trackRacelines } from '../js/pages/sim/model.js';
import { advance, resultChip, runnable, sequenceSummary, startSequence, totals } from '../js/pages/tests/model.js';

test('POST includes JSON and the page token and exposes API errors', async (t) => {
  t.mock.getter(api, 'token', () => 'fixture-token');
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/refresh');
    assert.equal(options.method, 'POST');
    assert.deepEqual(options.headers, { 'Content-Type': 'application/json', 'X-Apex-Token': 'fixture-token' });
    assert.equal(options.body, '{}');
    return Response.json({ error: { code: 'invalid_token', message: 'Token expired.' } }, { status: 403 });
  });
  await assert.rejects(api.post('/api/refresh', {}),
    (error) => error instanceof ApiError && error.status === 403 && error.code === 'invalid_token'
      && error.message === 'Token expired.');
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

test('map transforms account for top-left pixels, yaw and zoom anchor', () => {
  const map = { resolution: 0.125, origin: [-7, 5, Math.PI / 2], height_px: 200 };
  const world = pixelToWorld(38, 67, map);
  assert.ok(world.every((value, i) => Math.abs(value - [-23.625, 9.75][i]) < 1e-10));
  const view = fitBounds([-10, -5, 20, 15], 801, 433);
  const at = project(6, -2, view, 801, 433);
  const restored = unproject(...at, view, 801, 433);
  const zoomed = zoomAt(view, 1.5, at, 801, 433);
  assert.ok(restored.every((value, i) => Math.abs(value - [6, -2][i]) < 1e-10));
  assert.ok(project(...restored, zoomed, 801, 433).every((value, i) => Math.abs(value - at[i]) < 1e-10));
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
  assert.deepEqual(laps.map(({ name }) => name), ['Warm-up', 'Lap 1', 'Lap 2', 'Lap 4']);
  assert.deepEqual(lapChoices(times), [['all', 'All laps'], ['1', 'Warm-up'], ['2', 'Lap 1'], ['3', 'Lap 2'], ['5', 'Lap 4']]);
  assert.deepEqual(lapBarData(times, null, 3).marks.map(({ x, label }) => [x, label]),
    [[1, 'Warm-up'], [2, 'Lap 1'], [3, 'Lap 2 · Best'], [5, 'Lap 4']]);
  assert.deepEqual([0, 1, 2, 3].map((id) => lapLabel(id)), ['Outside laps', 'Warm-up', 'Lap 1', 'Lap 2']);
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

test('the map canvas draws both layers and reports cursor readings', (t) => {
  const frames = [];
  const drawFrames = () => frames.splice(0).forEach((draw) => draw());
  const labels = [], dashes = [];
  const context = new Proxy({
    measureText: (value) => ({ width: value.length * 6 }),
    fillText: (...args) => labels.push(args),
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
});

test('test result chips, totals and the run-all sequence', () => {
  assert.deepEqual(resultChip(null), { tone: 'neutral', label: 'Never run' });
  assert.deepEqual(resultChip({ state: 'running' }), { tone: 'info', label: 'Running' });
  assert.deepEqual(resultChip({ state: 'succeeded', counts: { passed: 247, failed: 0, errors: 0, skipped: 2, total: 249 } }), { tone: 'ok', label: '247 passed, 2 skipped' });
  assert.deepEqual(resultChip({ state: 'failed', counts: { passed: 5, failed: 2, errors: 1, skipped: 0, total: 8 } }), { tone: 'bad', label: '3 failed' });
  assert.deepEqual(resultChip({ state: 'failed', counts: null, exit_code: 2 }), { tone: 'bad', label: 'Failed (exit 2)' });
  assert.equal(resultChip({ state: 'stopped' }).tone, 'warn');
  const suites = [{ id: 'a', last: { state: 'succeeded', counts: { total: 10 } }, running: null }, { id: 'b', last: { state: 'failed' }, running: null },
    { id: 'c', last: null, running: 'job', unavailable: null }, { id: 'd', last: null, running: null, unavailable: 'node is not on PATH.' }];
  assert.deepEqual(totals(suites), { suites: 4, passing: 1, failing: 1, running: 1, never: 2, tests: 10 });
  assert.deepEqual(runnable(suites).map(({ id }) => id), ['a', 'b']);

  let sequence = startSequence(['a', 'b', 'c'], true);
  assert.equal(sequence.current, 'a');
  sequence = advance(sequence, 'succeeded');
  assert.deepEqual([sequence.current, sequence.queue], ['b', ['c']]);
  sequence = advance(sequence, 'failed');
  assert.deepEqual(sequence.current, null);
  assert.deepEqual(sequenceSummary(sequence), { passed: 1, failed: 1, skipped: 1 });
  let carryOn = advance(advance(startSequence(['a', 'b'], false), 'failed'), 'succeeded');
  assert.deepEqual([carryOn.current, sequenceSummary(carryOn)], [null, { passed: 1, failed: 1, skipped: 0 }]);
  assert.equal(startSequence([], true).current, null);
});

test('strips terminal control sequences while preserving log lines', () => {
  const stripAnsi = ansiStripper();
  assert.equal(stripAnsi('\x1b[31mERROR\x1b[0m\r\n\x1b[2Knext\x1b]0;title\x07\t42\x00'), 'ERROR\nnext\t42');
  assert.equal(stripAnsi('\x1b]8;;path\x1b\\linked\x1b]8;;\x1b\\'), 'linked');
  assert.equal(stripAnsi('start\x1b['), 'start');
  assert.equal(stripAnsi('31mred\x1b]hidden\x1b'), 'red');
  assert.equal(stripAnsi('\\plain\r'), 'plain\n');
  assert.equal(stripAnsi('\nnext'), 'next');
});

const flat = (lines) => lines.map((line) => line.map(([, text]) => text).join(''));

test('every token list reassembles to its source text', () => {
  const samples = {
    python: 'import os\n@cache\ndef run(x: int = 3):\n    """Doc\n    more"""\n    return f"{x}" + \'a\'  # note\n',
    cpp: '#include <vector>\n/* block\n   comment */ int main() { return 0x1F + 2.5f; } // tail\n',
    yaml: '/**:\n  ros__parameters:\n    gain: 1.5  # tune\n    - name: "x"\n',
    json: '{"a": [1, 2.5e3, true], "b": null}\n',
    shell: '#!/bin/sh\nset -eu\nname="$HOME/x"  # comment\n',
    cmake: 'add_executable(solver src/a.cpp)\ntarget_link_libraries(solver PRIVATE ${DEPS})\n',
    msg: '# Drive command\nstd_msgs/Header header\nuint8 MODE_STOP=0\nfloat64[<=3] tail\n',
    css: ':root { --a: #fff; }\n.card { color: red; /* x */ }\n',
    html: '<div class="a"><!-- c --><img src="x.png"></div>\n',
    markdown: '# Title\n\n- item with `code` and **bold**\n```py\nx = 1\n```\n',
  };
  for (const [language, text] of Object.entries(samples)) {
    assert.deepEqual(flat(tokenize(text, language)), splitLines(text), language);
  }
});

const ok = { checks: [{ status: 'ok', label: 'Docker daemon' }] };

test('a run starts only when the host is ready and nothing is mapping', () => {
  assert.equal(mappingStartBlock({ preflight: ok, active: false }), null);
  assert.equal(mappingStartBlock({ preflight: ok, active: true }), 'A mapping run is in progress.');
  assert.equal(mappingStartBlock({ preflight: null, active: false }), 'Checking the host…');
  const failing = { checks: [{ status: 'fail', label: 'ICRA simulator image' }, { status: 'warn', label: 'Disk' }] };
  assert.equal(mappingStartBlock({ preflight: failing, active: false }), '2 pre-flight checks need attention: ICRA simulator image.');
});

const maps = [{ id: 'competition' }, { id: 'practice' }];
const lines = ['candidate', 'practice', 'a', 'b', 'c', 'd'].map((id) => ({ id }));
const geometry = {
  id: 'practice', label: 'Practice', length_m: 12, s: [10, 11, 14, 19, 21],
  x: [0, 1, 25, -2, -1], y: [0, 1, 25, 2, 1], v: [3, 4, null, 3, 3],
  kappa: [0, -0.5, null, 1, 0], ax: [-3, -1, null, 2, 1],
};

test('map membership and selections preserve order, filter invalid ids and cap at four', () => {
  assert.equal(mapForLine({ map_id: 'practice' }, maps), maps[1]);
  assert.equal(mapForLine({ id: 'candidate' }, maps), maps[0]);
  assert.equal(mapForLine({ id: 'candidate' }, []), undefined);
  assert.deepEqual(selectedIds(lines, null, 'practice'), ['practice']);
  assert.deepEqual(selectedIds(lines, 'foreign', 'competition'), ['candidate']);
  assert.deepEqual(selectedIds(lines, 'b,c,c,missing,a,practice,d', 'practice'), ['b', 'c', 'a', 'practice']);
  assert.deepEqual(selectedIds(lines, '', 'practice'), []);
  assert.deepEqual(selectedIds([], 'practice', 'practice'), []);
  assert.deepEqual(selectLine(['b', 'a', 'c', 'd'], 'practice', true), ['b', 'a', 'c', 'd']);
  assert.deepEqual(selectLine(['b', 'a'], 'b', true), ['b', 'a']);
  assert.deepEqual(selectLine(['b', 'a'], 'b', false), ['a']);
  assert.deepEqual(selectLine(['a'], 'b', true), ['a', 'b']);
  assert.equal(detailHref('practice', ['b', 'a'], 'accel', true), '#/maps/practice?lines=b,a&color=accel&compare=1');
  assert.equal(detailHref('practice', []), '#/maps/practice?lines=');
});

test('profile charts line up with geometry, brake spans and the comparison grid', () => {
  const profile = { lat_acc: [0, -8, null, 9, 0], long_acc: [-1, -2, null, 1, -4],
    brake: [true, true, false, false, true] };
  const line = prepareLine(geometry, { profile });
  assert.deepEqual(line.s, [0, 1, 4, 9, 11]);
  assert.deepEqual(line.kappa, [0, -0.5, null, 1, 0]);
  assert.deepEqual(line.lat, profile.lat_acc);
  assert.deepEqual(line.long, profile.long_acc);
  assert.deepEqual(brakeRegions(line), [[0, 4], [11, 12]]);
  const second = { ...line, id: 'candidate', label: 'Candidate' };
  const charts = profileSeries([line, second], new Map([['practice', 0], ['candidate', 2]]));
  assert.deepEqual(charts[0].series, [
    { name: 'Practice', x: line.s, y: line.v, color: 0 },
    { name: 'Candidate', x: line.s, y: second.v, color: 2 },
  ]);
  assert.equal(charts[1].series[0].y, line.kappa);
  assert.deepEqual(charts[2].regions, [[0, 4], [11, 12]]);
  assert.equal(charts[3].series[1].y, profile.lat_acc);

  const compare = { s: [0, 6], dv: [0, -1], lateral_offset_m: [0.1, -0.2], time_delta_s: [0, 0.02] };
  const deltas = comparisonSeries(compare);
  assert.ok(deltas.every(({ series, references }) => series[0].x === compare.s && references[0].value === 0));
  assert.deepEqual(deltas.map(({ series }) => series[0].y), [compare.dv, compare.lateral_offset_m, compare.time_delta_s]);
});

test('links resolve relative to the document and stay inside the repository', () => {
  assert.deepEqual(resolveLink('docs/workflows.md', 'architecture.md#localization'), { kind: 'doc', path: 'docs/architecture.md', href: '#/docs?path=docs%2Farchitecture.md&anchor=localization' });
  assert.deepEqual(resolveLink('docs/workflows.md', '../f1tenth_mpc/src/a.cpp'), { kind: 'file', path: 'f1tenth_mpc/src/a.cpp', href: '#/repo/file?path=f1tenth_mpc%2Fsrc%2Fa.cpp' });
  assert.deepEqual(resolveLink('README.md', '#results'), { kind: 'anchor', anchor: 'results' });
  assert.deepEqual(resolveLink('README.md', 'https://example.org/x'), { kind: 'external', href: 'https://example.org/x' });
  assert.equal(resolveLink('README.md', '../outside.md'), null);
  assert.equal(resolveLink('README.md', 'mailto:a@b.c'), null);
  assert.equal(imageSource('docs/workflows.md', 'images/a b.png'), '/api/repo/raw?path=docs%2Fimages%2Fa%20b.png');
  assert.equal(imageSource('docs/workflows.md', 'https://x/y.png'), null);
});

test('matches required and optional hash route segments', () => {
  assert.deepEqual(matchRoute('/', '/'), {});
  assert.deepEqual(matchRoute('/jobs/:id?', '/jobs'), {});
  assert.deepEqual(matchRoute('/jobs/:id?', '/jobs/abc%20def'), { id: 'abc def' });
  assert.deepEqual(matchRoute('/runs/:id/:tab?', '/runs/a/solver'), { id: 'a', tab: 'solver' });
  assert.deepEqual(matchRoute('/repo/:id/:tab?', '/repo/mpc/files'), { id: 'mpc', tab: 'files' });
  assert.deepEqual(matchRoute('/repo/file', '/repo/file'), {});
  assert.deepEqual(matchRoute('/docs', '/docs'), {});
  assert.deepEqual(matchRoute('/maps', '/maps'), {});
  assert.deepEqual(matchRoute('/maps/:id', '/maps/practice'), { id: 'practice' });
  assert.equal(matchRoute('/maps/:id', '/maps'), null);
  assert.equal(matchRoute('/runs/:id/:tab?', '/runs'), null);
  assert.equal(matchRoute('/jobs/:id?', '/jobs/%zz'), null);
  assert.equal(matchRoute('/jobs/:id?', '/jobs/a/b'), null);
});

test('counts attempts separately from the verified baseline and plots only checked laps', () => {
  const baseline = { verified: true, paid_s: 15, lap_s: 4.815 };
  const progress = lapProgress({ baseline, candidates: [
    { verified: false, paid_s: 26, lap_s: 4.7 }, { verified: true, paid_s: 52, lap_s: 4.811 },
  ] });
  assert.equal(progress.count, '1 / 2');
  assert.deepEqual(progress.series.x, [15, 52]);
  assert.deepEqual(progress.series.y, [4.815, 4.811]);
});

test('launches with a map or hash-pinned witness using logged measurements', () => {
  const seed = { witness: 'practice-orbit-1234.npz', run: 'cli', witness_sha: 'abc', lap_s: 4.805, extra_mm: .975 };
  assert.match(seedLabel(seed), /4.805 s · \+0.975 mm · search cli/);
  assert.notEqual(seedKey(seed), seedKey({ ...seed, witness_sha: 'def' }));
  assert.deepEqual(startBody('practice', 600), { map_id: 'practice', budget_s: 600, workers: 1 });
  assert.deepEqual(startBody('practice', 1, seed).resume, { witness: seed.witness, witness_sha: 'abc', run: 'cli' });
  for (const budget of [0, NaN, Infinity]) assert.throws(() => startBody('map', budget));
  for (const workers of [0, 17, 1.5, NaN]) assert.throws(() => startBody('map', 600, undefined, workers));
  assert.equal(startBody('map', 600, undefined, 4).workers, 4);
  assert.equal(startBody('competition', 600).direction, undefined);
});

test('starting points are the few fastest on the chosen map and direction', () => {
  const seed = (run, lap_s, map_id = 'practice', direction = 'clockwise') => ({ run, witness: `${lap_s}.npz`, witness_sha: 'x', lap_s, map_id, direction });
  const seeds = [seed('cli', 4.0, null, null), seed('o', 4.1, 'competition'), seed('c', 4.2, 'practice', 'counterclockwise'),
    ...[4.9, 4.8, 4.7, 4.6, 4.5, 4.4, 5.0].map((lap, i) => seed('r' + i, lap))];
  const laps = (keep) => seedChoices(seeds, 'practice', 'clockwise', keep).map((s) => s.lap_s);
  assert.deepEqual(laps(), [4.4, 4.5, 4.6, 4.7, 4.8]);
  assert.deepEqual(laps(seedKey(seeds.at(-1))), [4.4, 4.5, 4.6, 4.7, 4.8, 5.0]);
  assert.deepEqual(seedChoices(seeds, 'practice', 'counterclockwise').map((s) => s.run), ['c']);
  assert.deepEqual(seedChoices(seeds, 'icra', 'clockwise'), []);
});

const weight = { key: 'weight_e_y', label: 'Lateral error weight', group: 'Heading', type: 'float', value: 4500, overlayable: true, tuned: true };
const count = { key: 'sqp_iterations', label: 'SQP iterations', group: 'SQP', type: 'int', value: 16, overlayable: true, tuned: false,
  description: 'Maximum solver iterations.' };

test('only changed values go into the overlay and names are checked like the server', () => {
  const edits = new Map([['weight_e_y', 5000], ['sqp_iterations', 16]]);
  assert.deepEqual(changedValues([weight, count], edits), { weight_e_y: 5000 });
  assert.equal(nameError('stiff-1_a'), '');
  for (const bad of ['', 'a b', '../x', 'x'.repeat(49)]) assert.notEqual(nameError(bad), '');
});

const form = { track: 'practice', laps: 6, raceline: '', overlay: '', runId: ' ', timeout: 240, native: false, lto: true,
  horizon: 30, isolation: true, sensorDelay: 0, sensorAge: 0, actuatorDelay: 12.5 };

test('request body carries only chosen optional fields and keeps invalid numbers invalid', () => {
  const body = requestBody(form);
  assert.deepEqual(Object.keys(body), ['track', 'total_laps', 'wall_timeout_s', 'advanced']);
  assert.equal(body.advanced.lto, true);
  assert.equal(body.advanced.actuator_delay_ms, 12.5);
  const chosen = requestBody({ ...form, raceline: 'practice', overlay: 'gentle', runId: ' my-run ', laps: '' });
  assert.equal(chosen.raceline_id, 'practice');
  assert.equal(chosen.overlay_id, 'gentle');
  assert.equal(chosen.run_id, 'my-run');
  assert.equal(JSON.parse(JSON.stringify(chosen)).total_laps, null);
});

test('start is blocked with the first reason that matters', () => {
  const failing = { checks: [{ label: 'Power profile', status: 'fail' }, { label: 'Docker', status: 'ok' }] };
  const passing = { checks: [{ label: 'Docker', status: 'ok' }] };
  assert.equal(simStartBlock({ preflight: passing, planError: '', active: true }), 'A trial is running.');
  assert.equal(simStartBlock({ preflight: null, planError: '', active: false }), 'Checking the host…');
  assert.match(simStartBlock({ preflight: failing, planError: 'x', active: false }), /1 pre-flight check needs attention: Power profile/);
  assert.equal(simStartBlock({ preflight: passing, planError: 'Laps must be a whole number.', active: false }), 'Laps must be a whole number.');
  assert.equal(simStartBlock({ preflight: passing, planError: '', active: false }), null);
});

test('raceline choices are only this track\'s reference and its few fastest lines', () => {
  const line = (id, time, map = 'practice') => ({ id, name: id.toUpperCase(), source: 'workspace', group: 'candidates', map_id: map, lap_time_s: time });
  const options = { racelines: [
    line('unplaced', 4.0, null), line('competition', 10, 'competition'), { ...line('practice', 4.8002), name: 'Practice' },
    line('a', null), ...[4.91, 4.92, 4.93, 4.94, 4.95, 4.96].map((time, i) => line('t' + i, time)),
  ] };
  const values = (keep) => racelineOptions(options, 'practice', keep).map(({ value }) => value);
  assert.deepEqual(values(), ['practice', 't0', 't1', 't2', 't3', 't4']);
  assert.deepEqual(values('a'), ['practice', 't0', 't1', 't2', 't3', 't4', 'a']);
  assert.equal(racelineOptions(options, 'practice')[0].label, 'Practice · 4.800 s');
  assert.equal(racelineOptions(options, 'practice', 'a').at(-1).label, 'A · no lap time');
  assert.equal(trackRacelines(options, 'practice').length, 8);
});

test('optimizer separates verified improvements, active work and newest attempt', () => {
  const baseline = { verified: true, paid_s: 15, lap_s: 4.811, extra_mm: 2 };
  const winner = { verified: true, paid_s: 80, lap_s: 4.79, extra_mm: 1.8, kind: 'verified_direct_sidecar' };
  const run = { baseline, candidates: [{ paid_s: 52, verified: false }, { paid_s: 81, verified: false }],
    proof_updates: [winner], phase: 'searching', foreground: { target_ms: 4731, stage: 'projecting' },
    sidecar: { target_ms: 4790, active: true } };
  assert.deepEqual(lapProgress(run).series.y, [4.811, 4.79]);
  assert.deepEqual(recentAttempts(run).map(r => [r.paid_s, r.lane]),
    [[81, 'Main search'], [80, 'Parallel search'], [52, 'Main search']]);
  assert.deepEqual(improvement(baseline, winner), { timeMs: 21, extraMm: -0.2 });
  assert.deepEqual(workStatus(run), ['Main search for 4.731 s · solving', 'Parallel search for 4.790 s']);
  assert.deepEqual(workStatus({ ...run, log_limited: true }), []);
  assert.match(workStatus({ ...run, phase: 'unknown' })[0], /^Last recorded/);
});

test('recorded reference geometry requires the run digest and keeps the map on mismatch', async (t) => {
  const { referenceData } = await import('../js/pages/runs/common.js');
  const recordedMap = { id: 'practice', version: 'pinned-map' };
  const expected = 'a'.repeat(64), replacement = 'b'.repeat(64);
  const reference = { id: 'practice', sha256: expected };
  const run = { reference, recorded_map: recordedMap };
  const line = { id: 'practice', sha256: replacement, x: [1, 2] };
  const request = t.mock.method(globalThis, 'fetch', async (path) => {
    assert.equal(path, '/api/racelines/practice');
    return Response.json(line);
  });
  assert.deepEqual(await referenceData(run), { map: recordedMap, line: null });
  assert.equal(request.mock.callCount(), 0); // Catalog SHA is not recording evidence.
  reference.recorded_sha256 = expected;
  assert.deepEqual(await referenceData(run), { map: recordedMap, line: null });
  line.sha256 = expected;
  assert.deepEqual(await referenceData(run), { map: recordedMap, line });
});
