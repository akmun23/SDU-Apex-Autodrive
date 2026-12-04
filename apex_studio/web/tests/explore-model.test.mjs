import assert from 'node:assert/strict';
import test from 'node:test';
import { activeAnchor, filterDocs, groupDocs, neighbours, outline, startDocument } from '../js/pages/docs-model.js';
import { areaOf, facets, groupResults, kindOf, matchParts, snippet } from '../js/pages/search-model.js';
import { advance, resultChip, runnable, sequenceSummary, startSequence, totals } from '../js/pages/tests-model.js';
import { arrange, flatten, matchPalette, parseQuery, pushRecent } from '../js/ui/palette-model.js';

const docs = [
  { path: 'README.md', title: 'SDU Apex Autodrive', group: 'root' },
  { path: 'docs/architecture.md', title: 'Runtime architecture', group: 'docs' },
  { path: 'docs/mpc.md', title: 'Nonlinear MPC', group: 'docs' },
];

test('document index filters on every word, groups in order and finds neighbours', () => {
  assert.deepEqual(filterDocs(docs, 'mpc docs').map(({ path }) => path), ['docs/mpc.md']);
  assert.equal(filterDocs(docs, '  ').length, 3);
  assert.deepEqual(groupDocs(docs).map(({ label, items }) => [label, items.length]), [['Repository', 1], ['docs', 2]]);
  assert.deepEqual(neighbours(docs, 'docs/architecture.md').next.path, 'docs/mpc.md');
  assert.deepEqual(neighbours(docs, 'README.md').previous, null);
  assert.deepEqual(neighbours(docs, 'missing.md'), { previous: null, next: null });
  assert.equal(startDocument(docs), 'docs/architecture.md');
  assert.equal(startDocument(docs.slice(0, 1)), 'README.md');
  assert.equal(startDocument([]), '');
});

test('outline indents relative to the shallowest heading and scroll-spy picks the reader position', () => {
  const toc = [{ level: 1, text: 'A', anchor: 'a' }, { level: 2, text: 'B', anchor: 'b' }, { level: 4, text: 'D', anchor: 'd' }, { level: 3, text: 'C', anchor: 'c' }];
  assert.deepEqual(outline(toc).map(({ anchor, depth }) => [anchor, depth]), [['a', 0], ['b', 1], ['c', 2]]);
  assert.deepEqual(outline([{ level: 2, text: 'X', anchor: 'x' }]).map(({ depth }) => depth), [0]);
  const headings = [{ anchor: 'a', top: -400 }, { anchor: 'b', top: 60 }, { anchor: 'c', top: 700 }];
  assert.equal(activeAnchor(headings, 110), 'b');
  assert.equal(activeAnchor([{ anchor: 'a', top: 300 }, { anchor: 'b', top: 900 }], 110), 'a');
  assert.equal(activeAnchor([], 110), null);
});

test('search parts mark every case-insensitive hit and snippets keep the first hit visible', () => {
  assert.deepEqual(matchParts('Apex apex', 'APEX'), [{ text: 'Apex', hit: true }, { text: ' ', hit: false }, { text: 'apex', hit: true }]);
  assert.deepEqual(matchParts('abc', ''), [{ text: 'abc', hit: false }]);
  const long = `${'x'.repeat(300)}needle${'y'.repeat(300)}`;
  const cut = snippet(long, 'needle', 100);
  assert.ok(cut.includes('needle') && cut.startsWith('…') && cut.endsWith('…') && cut.length <= 102);
  assert.equal(snippet('  short  ', 'short'), 'short');
});

test('search results group by file and filter by folder and file type', () => {
  const results = [{ path: 'docs/mpc.md', line: 3, text: 'a' }, { path: 'docs/mpc.md', line: 9, text: 'b' },
    { path: 'f1tenth_mpc/src/a.cpp', line: 1, text: 'c' }, { path: 'README.md', line: 2, text: 'd' }];
  assert.equal(areaOf('README.md'), 'repository root');
  assert.equal(areaOf('docs/mpc.md'), 'docs');
  assert.equal(kindOf('x.cpp'), 'cpp');
  assert.equal(kindOf('x.unknown'), 'other');
  assert.deepEqual(groupResults(results).map(({ path, lines }) => [path, lines.length]), [['docs/mpc.md', 2], ['f1tenth_mpc/src/a.cpp', 1], ['README.md', 1]]);
  assert.deepEqual(groupResults(results, { area: 'docs' }).map(({ path }) => path), ['docs/mpc.md']);
  assert.deepEqual(groupResults(results, { kind: 'markdown' }).map(({ path }) => path), ['docs/mpc.md', 'README.md']);
  assert.deepEqual(facets(results).areas[0], { value: 'docs', count: 2 });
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

test('palette prefixes pick a source, other text ranks every source, recents stay unique', () => {
  assert.deepEqual(parseQuery('  >runs'), { mode: 'page', term: 'runs' });
  assert.deepEqual(parseQuery('/ server.py'), { mode: 'file', term: 'server.py' });
  assert.deepEqual(parseQuery('mpc'), { mode: null, term: 'mpc' });
  const items = [
    { kind: 'page', label: 'Runs', path: '/runs' }, { kind: 'page', label: 'Repository', path: '/repo' },
    { kind: 'component', label: 'Model predictive control', detail: 'f1tenth_mpc', path: '/repo/mpc' },
    { kind: 'doc', label: 'Nonlinear MPC', detail: 'docs/mpc.md', path: '/docs?path=docs%2Fmpc.md' },
    { kind: 'run', label: 'practice-2026', detail: 'practice · succeeded', path: '/runs/practice-2026' },
  ];
  const kinds = (sections) => sections.map(({ kind }) => kind);
  assert.deepEqual(kinds(arrange({ items, raw: '' })), ['page', 'run']);
  assert.deepEqual(kinds(arrange({ items, raw: 'mpc' })), ['component', 'doc', 'search']);
  assert.deepEqual(kinds(arrange({ items, raw: '>re' })), ['page']);
  assert.deepEqual(flatten(arrange({ items, raw: '#prac' })).map(({ label }) => label), ['practice-2026']);
  const files = [{ kind: 'file', label: 'server.py', detail: 'apex_studio', path: '/repo/file?path=apex_studio%2Fserver.py' }];
  assert.deepEqual(kinds(arrange({ items, files, raw: '/server' })), ['file']);
  assert.equal(arrange({ items, raw: 'mpc' }).at(-1).items[0].path, '/search?q=mpc');
  const recent = pushRecent(pushRecent([], items[0]), items[1]);
  assert.deepEqual(pushRecent(recent, items[0]).map(({ label }) => label), ['Runs', 'Repository']);
  assert.deepEqual(kinds(arrange({ items, recents: recent, raw: '' })), ['recent', 'page', 'run']);
  assert.deepEqual(matchPalette(items, 'xyz'), []);
});
