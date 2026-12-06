import assert from 'node:assert/strict';
import test from 'node:test';
import { DIAGRAM, applicableTabs, breadcrumbs, connections, fileHref, formatSize, isRacelineCsv, languageTotals, layoutArchitecture, lineRange, parseCsv,
  repositoryTotals, resolveTab, statusLabel, vscodeUri } from '../js/pages/repo-model.js';

const lanes = [{ id: 'a', label: 'A' }, { id: 'b', label: 'B' }, { id: 'c', label: 'C' }];
const nodes = [
  { id: 'x', lane: 'a' }, { id: 'y', lane: 'b' }, { id: 'z', lane: 'b' }, { id: 'w', lane: 'c' },
];
const edges = [
  { from: 'x', to: 'y', topic: '/one' }, { from: 'x', to: 'w', topic: '/two' }, { from: 'y', to: 'z', topic: '/three' },
  { from: 'w', to: 'y', topic: '/back' }, { from: 'w', to: 'x', topic: '/back2' }, { from: 'z', to: 'y', topic: '/up' },
];

test('architecture layout puts lanes left to right and stacks nodes within a lane', () => {
  const layout = layoutArchitecture({ lanes, nodes, edges });
  const at = Object.fromEntries(layout.nodes.map((node) => [node.id, node]));
  assert.ok(at.x.x < at.y.x && at.y.x < at.w.x);
  assert.equal(at.y.x, at.z.x);
  assert.equal(at.z.y - at.y.y, DIAGRAM.node.height + DIAGRAM.gapY);
  assert.equal(layout.lanes.length, 3);
  assert.ok(layout.width >= at.w.x + at.w.width && layout.height >= at.z.y + at.z.height);
  for (const edge of layout.edges) assert.match(edge.path, /^M[\d.\- ]+[CL]/);
});

test('edges leave the right side forward, arc over the nodes backwards and run straight within a lane', () => {
  const layout = layoutArchitecture({ lanes, nodes, edges });
  const at = Object.fromEntries(layout.nodes.map((node) => [node.id, node]));
  const edge = Object.fromEntries(layout.edges.map((item) => [item.topic, item]));
  assert.ok(edge['/one'].path.startsWith(`M${at.x.x + at.x.width} ${at.x.y + at.x.height / 2} C`));
  assert.ok(edge['/back'].path.startsWith(`M${at.w.x + at.w.width / 2 - 18} ${at.w.y} C`));
  assert.ok(edge['/back'].anchor.y < at.w.y);
  assert.match(edge['/three'].path, /^M[\d.]+ [\d.]+ L/);
  assert.notEqual(edge['/back'].path, edge['/back2'].path);
  assert.equal(new Set(layout.edges.map((item) => item.id)).size, edges.length);
});

test('connections list a node\'s inputs, outputs and neighbours', () => {
  const layout = layoutArchitecture({ lanes, nodes, edges });
  const around = connections(layout, 'y');
  assert.deepEqual(around.incoming.map((edge) => edge.topic).sort(), ['/back', '/one', '/up']);
  assert.deepEqual(around.outgoing.map((edge) => edge.topic), ['/three']);
  assert.deepEqual([...around.related].sort(), ['w', 'x', 'y', 'z']);
});

const detail = (overrides = {}) => ({ configs: [], docs: [], test_files: [], tests: { files: 0 }, interfaces: {}, ...overrides });

test('tabs appear only where there is something to show', () => {
  assert.deepEqual(applicableTabs(detail()).map(({ id }) => id), ['overview', 'files']);
  const full = detail({ configs: [{}], docs: [{}], test_files: [{}], interfaces: { targets: [{}] } });
  assert.deepEqual(applicableTabs(full).map(({ id }) => id), ['overview', 'files', 'config', 'interfaces', 'tests', 'docs']);
  assert.equal(applicableTabs(detail({ interfaces: { profiles: [{}] } })).some(({ id }) => id === 'config'), true);
  assert.equal(applicableTabs(detail({ tests: { files: 3 } })).some(({ id }) => id === 'tests'), true);
  assert.equal(resolveTab(detail(), 'tests'), 'overview');
  assert.equal(resolveTab(full, 'tests'), 'tests');
});

test('file facts: sizes, breadcrumbs, links and line ranges', () => {
  assert.deepEqual([formatSize(512), formatSize(2048), formatSize(15000), formatSize(3 * 1024 * 1024)], ['512 B', '2.0 KiB', '15 KiB', '3.0 MiB']);
  assert.deepEqual(breadcrumbs('a/b/c.py'), [{ name: 'a', path: 'a', last: false }, { name: 'b', path: 'a/b', last: false }, { name: 'c.py', path: 'a/b/c.py', last: true }]);
  assert.equal(fileHref('a b/c.py', 12, 14), '#/repo/file?path=a+b%2Fc.py&line=12&end=14');
  assert.equal(fileHref('a.py'), '#/repo/file?path=a.py');
  assert.equal(vscodeUri('/home/me/repo/', 'src/a b.cpp', 7), 'vscode://file/home/me/repo/src/a%20b.cpp:7');
  assert.deepEqual(lineRange(new URLSearchParams('line=3&end=5'), 10), { start: 3, end: 5 });
  assert.deepEqual(lineRange(new URLSearchParams('line=3&end=99'), 10), { start: 3, end: 10 });
  assert.deepEqual(lineRange(new URLSearchParams('line=3&end=1'), 10), { start: 3, end: 3 });
  assert.equal(lineRange(new URLSearchParams('line=0'), 10), null);
  assert.equal(lineRange(new URLSearchParams('line=11'), 10), null);
  assert.deepEqual(['??', ' M', 'A ', 'D ', 'R '].map(statusLabel), ['untracked', 'modified', 'added', 'deleted', 'renamed']);
});

test('csv preview detects delimiters, comment headers and numeric columns', () => {
  const text = '# s_m,x_m,y_m,label\n0,1.5,2,a\n1,2.5,3,"b,c"\n# note\n2,3,4,d\n';
  const csv = parseCsv(text);
  assert.deepEqual(csv.header, ['s_m', 'x_m', 'y_m', 'label']);
  assert.deepEqual(csv.numeric, [true, true, true, false]);
  assert.deepEqual(csv.rows[1], ['1', '2.5', '3', 'b,c']);
  assert.equal(csv.total, 3);
  assert.equal(isRacelineCsv(csv.header), true);
  assert.equal(isRacelineCsv(['a', 'b']), false);
  assert.equal(parseCsv('a;b\n1;2\n').header.length, 2);
  assert.equal(parseCsv('h\n1\n2\n3\n', 2).rows.length, 2);
  assert.equal(parseCsv('').header.length, 0);
  const tagged = parseCsv('# witness/v1\n# s_m,x_m,y_m\n0,1,2\n1,2,3\n');
  assert.deepEqual(tagged.header, ['s_m', 'x_m', 'y_m']);
  assert.equal(tagged.total, 2);
  assert.deepEqual(parseCsv('h\n1\n2\n').rows, [['1'], ['2']]);
});

test('language and repository totals aggregate the component stats', () => {
  const components = [
    { stats: { files: 2, lines_by_language: { Python: 10, YAML: 4 } }, tests: { files: 1 } },
    { stats: { files: 3, lines_by_language: { Python: 5 } }, tests: { files: 0 } },
  ];
  assert.deepEqual(languageTotals(components), [{ language: 'Python', lines: 15 }, { language: 'YAML', lines: 4 }]);
  assert.deepEqual(repositoryTotals(components), { files: 5, lines: 19, tests: 1 });
});
