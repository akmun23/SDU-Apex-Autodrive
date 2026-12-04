import assert from 'node:assert/strict';
import test from 'node:test';
import { lapSeries, pollDelay, practiceTargets, prepareBody, routeLayers } from '../js/pages/optimizer-model.js';

test('polls live optimizer phases at 2 s and idle phases at 10 s', () => {
  for (const phase of ['running', 'pausing']) assert.equal(pollDelay(phase), 2000);
  for (const phase of ['empty', 'ready', 'paused', 'finished', 'failed']) assert.equal(pollDelay(phase), 10000);
});

test('sends the revision with the selected inputs and scopes Practice target lines', () => {
  assert.deepEqual(prepareBody({ route: 'r', direction: 'clockwise', seed: '' }, { id: 'revision' }),
    { route_id: 'r', direction: 'clockwise', seed_id: null, expected_revision: 'revision' });
  assert.equal(prepareBody({ route: 'r', direction: 'clockwise', seed: 'witness' }).expected_revision, null);
  assert.deepEqual(practiceTargets({ practice_reference: true, direction: 'clockwise' }).map(({ value }) => value), [4.825, 4.8]);
  assert.deepEqual(practiceTargets({ practice_reference: true, direction: 'counterclockwise' }), []);
  assert.deepEqual(practiceTargets({ practice_reference: false, direction: 'clockwise' }), []);
});

test('closes preview polylines, reverses direction markers, and holds the last verified lap', () => {
  const routes = [{ id: 'r', preview: [[0, 0], [0, 1], [1, 0]] }];
  const clockwise = routeLayers(routes, 'r', 'clockwise');
  const opposite = routeLayers(routes, 'r', 'counterclockwise');
  assert.deepEqual(clockwise.layers[0].x, [0, 0, 1, 0]);
  assert.equal(clockwise.markers[0].yaw, Math.PI / 2);
  assert.equal(opposite.markers[0].yaw, 0);
  assert.deepEqual(routeLayers(routes, null, 'clockwise').markers, []);
  assert.deepEqual(lapSeries([{ t: 1, lap_s: 4.9 }, { t: 3, lap_s: 4.8 }], 5),
    { name: 'Best lap', mode: 'step', x: [1, 3, 5], y: [4.9, 4.8, 4.8] });
});
