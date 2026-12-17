import assert from 'node:assert/strict';
import test from 'node:test';
import { importBody, mapName, progressFacts, startBlock, startBody } from '../js/pages/mapping-model.js';

const ok = { checks: [{ status: 'ok', label: 'Docker daemon' }] };

test('a run starts only when the host is ready and nothing is mapping', () => {
  assert.equal(startBlock({ preflight: ok, active: false }), null);
  assert.equal(startBlock({ preflight: ok, active: true }), 'A mapping run is in progress.');
  assert.equal(startBlock({ preflight: null, active: false }), 'Checking the host…');
  const failing = { checks: [{ status: 'fail', label: 'ICRA simulator image' }, { status: 'warn', label: 'Disk' }] };
  assert.equal(startBlock({ preflight: failing, active: false }), '2 pre-flight checks need attention: ICRA simulator image.');
});

test('request bodies carry the track and an optional run name', () => {
  assert.deepEqual(startBody({ track: 'icra', runId: '  ' }), { track: 'icra' });
  assert.deepEqual(startBody({ track: 'icra', runId: ' lap-1 ' }), { track: 'icra', run_id: 'lap-1' });
  assert.deepEqual(importBody({ run_id: 'icra-1' }, ' icra-own '), { run_id: 'icra-1', name: 'icra-own' });
  assert.equal(mapName('x'.repeat(64)).length, 48);
});

test('progress shows unknown values as dashes', () => {
  assert.deepEqual(progressFacts({ distance_m: 12.34, speed_mps: 0.351, lap_count: 0, collisions: 0, map_size: [350, 876] }),
    [['Distance', '12.3 m'], ['Speed', '0.35 m/s'], ['Laps', '0'], ['Collisions', '0'], ['Map cells', '350 × 876']]);
  assert.deepEqual(progressFacts({ map_size: null }).map(([, value]) => value), ['— m', '— m/s', '—', '—', '—']);
});
