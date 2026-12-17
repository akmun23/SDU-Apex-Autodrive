import assert from 'node:assert/strict';
import test from 'node:test';
import { describeSearch, exportBody, seedChoices, lapProgress, lineUrl, searchDelay, seedKey, seedLabel, shownWitness, startBody } from '../js/pages/optimizer-model.js';

test('distinguishes preparation, search errors, stopped jobs and missing evidence', () => {
  assert.match(describeSearch({ phase: 'starting' }), /proposing a lap/);
  assert.match(describeSearch({ phase: 'starting', resume_source: 'file' }), /replay/);
  assert.match(describeSearch({ phase: 'failed' }), /failed without a summary/);
  assert.match(describeSearch({ phase: 'stopped' }), /stopped without a summary/);
  assert.match(describeSearch({ phase: 'unknown' }), /unknown/);
  const failure = 'map, model or route identity mismatch';
  assert.match(describeSearch({ stop: 'search error', failure, resume_source: 'lap.npz' }), /Witness rejected.*identity mismatch/);
  for (const [stop, message] of [
    ['search budget', /ran out/], ['search budget reserve', /final verification/],
    ['smallest literal cut exhausted', /1 ms/], ['no admissible initial lap', /No initial lap/],
    ['tested portfolio exhausted', /Every tested/], ['tested portfolio and smaller cuts exhausted', /smaller time cuts/], ['outer budget censored margin attempt', /cut off/],
    ['search budget exhausted during portfolio', /ran out/], ['user interrupted', /stopped/], ['search error', /error/],
  ]) assert.match(describeSearch({ stop }), message);
  assert.equal(searchDelay([{ phase: 'starting' }]), 2000);
  assert.equal(searchDelay([{ phase: 'finished' }, { phase: 'searching' }]), 2000);
  assert.equal(searchDelay([{ phase: 'stopped' }]), 10000);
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
  assert.deepEqual(startBody('practice', 600), { map_id: 'practice', budget_s: 600, direction: 'clockwise', workers: 1 });
  assert.deepEqual(startBody('practice', 1, seed).resume, { witness: seed.witness, witness_sha: 'abc', run: 'cli' });
  for (const budget of [0, NaN, Infinity]) assert.throws(() => startBody('map', budget));
  for (const workers of [0, 17, 1.5, NaN]) assert.throws(() => startBody('map', 600, undefined, workers));
  assert.equal(startBody('map', 600, undefined, 4).workers, 4);
  assert.equal(startBody('competition', 600, undefined, 1, 'counterclockwise').direction, 'counterclockwise');
  assert.throws(() => startBody('practice', 600, undefined, 1, 'counterclockwise'));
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

test('draws the picked verified witness, else the best one', () => {
  const rows = [{ witness: 'a.npz', verified: true, witness_sha: 'aa' }, { witness: 'b.npz', verified: true, witness_sha: 'bb' },
    { witness: 'c.npz', verified: false, witness_sha: 'cc' }];
  const run = { witnesses: rows, best: rows[1] };
  assert.equal(shownWitness(run, undefined).witness, 'b.npz');
  assert.equal(shownWitness(run, 'a.npz').witness, 'a.npz');
  assert.equal(shownWitness(run, 'c.npz').witness, 'b.npz');
  assert.equal(shownWitness({ witnesses: [rows[2]], best: null }, 'c.npz'), null);
  assert.deepEqual(exportBody(rows[0]), { witness: 'a.npz', witness_sha: 'aa' });
  assert.deepEqual(exportBody(rows[0], 'practice', 'clockwise'), { witness: 'a.npz', witness_sha: 'aa', map_id: 'practice', direction: 'clockwise' });
  assert.equal(lineUrl('workspace:x', rows[0]), '/api/optimizer/workspace%3Ax/line/a.npz?sha=aa');
});
