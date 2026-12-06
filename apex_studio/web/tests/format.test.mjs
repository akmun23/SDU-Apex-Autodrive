import assert from 'node:assert/strict';
import test from 'node:test';
import { ago, ansiStripper, dateTime, duration, formatNumber } from '../js/core/format.js';

test('formats ISO-like local timestamps and units', () => {
  const start = new Date(2026, 11, 4, 11, 30, 0).toISOString();
  assert.equal(dateTime(start), '2026-12-04 11:30');
  assert.equal(dateTime('invalid'), '—');
  assert.equal(duration(start, null, Date.parse(start) + 62000), '1 min 2 s');
  assert.equal(duration(start, new Date(Date.parse(start) + 3_720_000).toISOString()), '1 h 2 min');
  assert.equal(ago(start, Date.parse(start) + 500), 'Now');
  assert.equal(ago(start, Date.parse(start) + 3200), '3 s ago');
  assert.equal(formatNumber(4000.12), '4,000.1');
  assert.equal(formatNumber(null), '—');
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
