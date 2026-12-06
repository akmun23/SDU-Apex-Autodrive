import assert from 'node:assert/strict';
import test from 'node:test';
import { api, ApiError } from '../js/core/api.js';

test('GET passes cancellation and returns a JSON object', async (t) => {
  const { signal } = new AbortController();
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/jobs');
    assert.equal(options.signal, signal);
    return Response.json({ jobs: [] });
  });
  assert.deepEqual(await api.get('/api/jobs', { signal }), { jobs: [] });
});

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

test('DELETE carries the same token and an empty JSON body', async (t) => {
  t.mock.getter(api, 'token', () => 'fixture-token');
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/params/overlay/stiff');
    assert.equal(options.method, 'DELETE');
    assert.deepEqual(options.headers, { 'Content-Type': 'application/json', 'X-Apex-Token': 'fixture-token' });
    assert.equal(options.body, '{}');
    return Response.json({ deleted: 'stiff' });
  });
  assert.deepEqual(await api.delete('/api/params/overlay/stiff'), { deleted: 'stiff' });
});
