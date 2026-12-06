import assert from 'node:assert/strict';
import test from 'node:test';
import { clock, lapChips, outline, planText, racelineOptions, requestBody, startBlock } from '../js/pages/sim-model.js';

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
  assert.equal(startBlock({ preflight: passing, planError: '', active: true }), 'A trial is running.');
  assert.equal(startBlock({ preflight: null, planError: '', active: false }), 'Checking the host…');
  assert.match(startBlock({ preflight: failing, planError: 'x', active: false }), /1 pre-flight check needs attention: Power profile/);
  assert.equal(startBlock({ preflight: passing, planError: 'Laps must be a whole number.', active: false }), 'Laps must be a whole number.');
  assert.equal(startBlock({ preflight: passing, planError: '', active: false }), null);
});

test('raceline choices list the track reference first and skip the other track', () => {
  const options = { racelines: [
    { id: 'b', name: 'Beta', source: 'workspace', group: 'candidates', map_id: null, lap_time_s: 4.9 },
    { id: 'competition', name: 'Competition', source: 'repo', group: 'competition', map_id: 'competition', lap_time_s: 10 },
    { id: 'practice', name: 'Practice', source: 'repo', group: 'practice', map_id: 'practice', lap_time_s: 4.8002 },
    { id: 'a', name: 'Alpha', source: 'repo', group: 'practice_x', map_id: 'practice', lap_time_s: null },
  ] };
  assert.deepEqual(racelineOptions(options, 'practice'), [
    { value: 'practice', label: 'Practice · 4.800 s · Repository' },
    { value: 'a', label: 'Alpha · no lap time · Repository' },
    { value: 'b', label: 'Beta · 4.900 s · candidates' },
  ]);
});

test('lap chips compare scored laps with the reference and flag the best one', () => {
  const chips = lapChips([{ lap: 1, time_s: 5.75, warmup: true }, { lap: 2, time_s: 4.83, warmup: false },
    { lap: 3, time_s: 4.79, warmup: false }], 4.8);
  assert.deepEqual(chips.map(({ warmup, best }) => [warmup, best]), [[true, false], [false, false], [false, true]]);
  assert.equal(chips[0].delta, null);
  assert.ok(Math.abs(chips[1].delta - 0.03) < 1e-9);
  assert.equal(lapChips([{ lap: 2, time_s: 4.8, warmup: false }], null)[0].delta, null);
});

test('clock and plan text format for display', () => {
  assert.equal(clock(0), '0:00');
  assert.equal(clock(65.9), '1:05');
  assert.equal(clock(-3), '0:00');
  assert.equal(planText({ env_summary: { A: '1', B: '' }, argv_summary: 'tools/sim/run_trial.sh practice x' }),
    'A=1\ntools/sim/run_trial.sh practice x');
});

test('outline flips y to map orientation and pads the bounding box', () => {
  const shape = outline([0, 4, 4, 0], [0, 0, 2, 2], 4);
  assert.equal(shape.points, '0.000,0.000 4.000,0.000 4.000,-2.000 0.000,-2.000');
  assert.equal(shape.box, '-0.24 -2.24 4.48 2.48');
  assert.equal(outline(Array.from({ length: 1000 }, (_, i) => i), Array.from({ length: 1000 }, () => 0), 100).points.split(' ').length, 100);
});
