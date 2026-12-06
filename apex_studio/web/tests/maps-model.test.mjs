import assert from 'node:assert/strict';
import test from 'node:test';
import { diverging } from '../js/charts/colors.js';
import { brakeRegions, comparisonSeries, cornerBox, cornerHighlight, detailHref, lineColors, mapForLine,
  importName, mapMetric, prepareLine, profileSeries, selectLine, selectedIds, toBase64 } from '../js/pages/maps-model.js';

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

test('categorical colours stay with the selected lines when the primary line changes', () => {
  const initial = lineColors(['a', 'b', 'c', 'd'], new Map());
  assert.deepEqual([...initial.values()], [0, 1, 2, 3]);
  const next = lineColors(['b', 'c', 'd', 'practice'], initial);
  assert.deepEqual([...next], [['b', 1], ['c', 2], ['d', 3], ['practice', 4]]);
});

test('map metric domains omit missing samples and acceleration colours meet at zero', () => {
  const line = prepareLine(geometry);
  assert.deepEqual(mapMetric(line, 'speed').domain, [3, 4]);
  assert.deepEqual(mapMetric(line, 'curvature').values, [0, 0.5, null, 1, 0]);
  assert.deepEqual(mapMetric(line, 'curvature').domain, [0, 1]);
  const accel = mapMetric(line, 'accel');
  assert.deepEqual(accel.domain, [-3, 2]);
  assert.equal(accel.unit, 'm/s²');
  assert.equal(accel.ramp(0, 'dark'), diverging(0, 'dark'));
  assert.equal(accel.ramp(0.6, 'dark'), diverging(0.5, 'dark'));
  assert.equal(accel.ramp(1, 'light'), diverging(1, 'light'));
  assert.deepEqual(mapMetric({ ...line, v: [4, 4] }, 'speed').domain, [4, 4]);
  assert.equal(mapMetric({ ...line, long: [null, null] }, 'accel').domain, null);
});

test('corner zoom covers geometry on both sides of start and includes the precise apex', () => {
  const line = prepareLine(geometry, { corners: [{ s_m: 10, start_s_m: 19, length_m: 5, x: -3, y: 1 }] });
  const corner = line.corners[0];
  assert.deepEqual(cornerHighlight(line, corner), { x: 0, regions: [[9, 12], [0, 2]] });
  assert.deepEqual(cornerBox(line, corner), [-5, -2, 3, 4]);
  assert.deepEqual(cornerBox(line, { x: 20, y: -3, s_m: 6, start_s_m: 6, length_m: 1 }), [18, -5, 22, -1]);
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

test('uploaded file names become catalog names the server accepts', () => {
  const accepted = /^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/;
  assert.equal(importName('track map (v2).png'), 'track-map-v2');
  assert.equal(importName('_hidden.final.yaml'), 'hidden-final');
  assert.equal(importName('.png'), '');
  assert.equal(importName('plain'), 'plain');
  for (const name of ['monza.pgm', 'ü ber.csv', 'a'.repeat(80) + '.png', '--x']) {
    const result = importName(name);
    assert.ok(result === '' || accepted.test(result), result);
  }
  assert.equal(importName('a'.repeat(80)).length, 48);
});

test('base64 of large buffers matches the standard encoding', () => {
  const bytes = Uint8Array.from({ length: 100_000 }, (_, i) => (i * 31) % 256);
  assert.equal(toBase64(bytes.buffer), Buffer.from(bytes).toString('base64'));
  assert.equal(toBase64(new ArrayBuffer(0)), '');
});
