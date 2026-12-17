import assert from 'node:assert/strict';
import test from 'node:test';
import { matchRoute } from '../js/core/router.js';
import { matchPalette } from '../js/ui/palette.js';
import { nav } from '../js/nav.js';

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

test('palette ranks prefix and fuzzy matches and keeps the registry order on ties', () => {
  assert.deepEqual(matchPalette(nav, '').map(({ id }) => id), ['home', 'sim', 'mapping', 'optimizer', 'runs', 'maps', 'params', 'repo', 'docs', 'search', 'tests', 'jobs']);
  assert.equal(nav.find(({ id }) => id === 'maps').group, 'Inspect');
  assert.deepEqual(matchPalette(nav, '  jbs ').map(({ id }) => id), ['jobs']);
  assert.deepEqual(matchPalette(nav, 'over').map(({ id }) => id), ['home']);
  assert.deepEqual(matchPalette(nav, 'unavailable'), []);
});
