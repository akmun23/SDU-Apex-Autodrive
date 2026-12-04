import assert from 'node:assert/strict';
import test from 'node:test';
import { bump, changedValues, deltaText, diffGroups, editorRecords, formatValue, groupRecords, matches, nameError, parseEdit, stepFor }
  from '../js/pages/params-model.js';

const weight = { key: 'weight_e_y', label: 'Lateral error weight', group: 'Heading', type: 'float', value: 4500, overlayable: true, tuned: true };
const count = { key: 'sqp_iterations', label: 'SQP iterations', group: 'SQP', type: 'int', value: 16, overlayable: true, tuned: false,
  description: 'Maximum solver iterations.' };
const topic = { key: 'odom_topic', label: 'Odom topic', group: 'General', type: 'string', value: '/odom', overlayable: false, tuned: false };
const profile = { groups: ['Heading', 'SQP', 'General'], parameters: [weight, count, topic] };

test('values keep their YAML type when shown', () => {
  assert.equal(formatValue(weight), '4500.0');
  assert.equal(formatValue({ type: 'float', value: 0.36 }), '0.36');
  assert.equal(formatValue(count), '16');
  assert.equal(formatValue({ type: 'bool', value: false }), 'false');
  assert.equal(formatValue({ type: 'list', value: [1, 2] }), '[1,2]');
  assert.equal(formatValue({ type: 'float', value: null }), '—');
});

test('steps follow the magnitude and repeated clicks do not drift', () => {
  assert.equal(stepFor(weight), 100);
  assert.equal(stepFor({ type: 'float', value: 0.5 }), 0.01);
  assert.equal(stepFor({ type: 'float', value: 0 }), 0.1);
  assert.equal(stepFor(count), 1);
  let value = 0.07;
  const small = { type: 'float', value };
  for (let index = 0; index < 3; index += 1) value = bump(small, value, 1);
  assert.equal(value, 0.073);
  assert.equal(bump(weight, 4500, -1), 4400);
});

test('edits are validated against the parameter type', () => {
  assert.deepEqual(parseEdit(weight, ' 5000 '), { value: 5000 });
  assert.match(parseEdit(weight, '').error, /Enter a number/);
  assert.match(parseEdit(weight, 'abc').error, /finite/);
  assert.match(parseEdit(weight, 'Infinity').error, /finite/);
  assert.match(parseEdit(count, '12.5').error, /whole/);
  assert.deepEqual(parseEdit(count, '12'), { value: 12 });
});

test('deltas read as percent of the base or the plain change from zero', () => {
  assert.equal(deltaText(4500, 4950), '+10.0 %');
  assert.equal(deltaText(4500, 2250), '−50.0 %');
  assert.equal(deltaText(100, 350), '+250 %');
  assert.equal(deltaText(0, 0.25), '+0.25');
  assert.equal(deltaText(5, 5), '');
});

test('only changed values go into the overlay and names are checked like the server', () => {
  const edits = new Map([['weight_e_y', 5000], ['sqp_iterations', 16]]);
  assert.deepEqual(changedValues([weight, count], edits), { weight_e_y: 5000 });
  assert.equal(nameError('stiff-1_a'), '');
  for (const bad of ['', 'a b', '../x', 'x'.repeat(49)]) assert.notEqual(nameError(bad), '');
});

test('the editor lists tuned weights first and every numeric parameter on request', () => {
  assert.deepEqual(editorRecords(profile, false).map((record) => record.key), ['weight_e_y']);
  assert.deepEqual(editorRecords(profile, true).map((record) => record.key), ['weight_e_y', 'sqp_iterations']);
});

test('search matches key, label, group and description and keeps group order', () => {
  assert.ok(matches(count, 'maximum solver'));
  assert.ok(matches(weight, 'LATERAL'));
  assert.ok(!matches(topic, 'sqp'));
  assert.deepEqual(groupRecords(profile, '').map((group) => group.name), ['Heading', 'SQP', 'General']);
  assert.deepEqual(groupRecords(profile, 'sqp').map((group) => group.name), ['SQP']);
  const rows = [{ key: 'a_gain', label: 'A gain', group: 'Gains' }, { key: 'b_limit', label: 'B limit', group: 'Limits' }];
  assert.deepEqual(diffGroups(rows, 'limit').map((group) => group.name), ['Limits']);
});
