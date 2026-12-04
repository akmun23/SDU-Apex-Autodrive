import assert from 'node:assert/strict';
import test from 'node:test';
import { anchorsFor, imageSource, inlines, parse, resolveLink, slug } from '../js/core/markdown.js';

test('heading anchors follow the server outline rules', () => {
  assert.equal(slug('Setup & `run`: [the docs](x.md)'), 'setup--run-the-docs');
  assert.equal(slug('Läufe 2 – fast'), 'läufe-2--fast');
  assert.deepEqual(anchorsFor(['Usage', 'Usage', 'Usage']), ['usage', 'usage-1', 'usage-2']);
});

test('blocks: headings, fences hide markdown, rules, quotes', () => {
  const tree = parse('# Title\n\nText line one\nline two\n\n```sh\n# not a heading\n```\n\n---\n> quoted\n> more\n');
  assert.deepEqual(tree.map((block) => block.type), ['heading', 'paragraph', 'code', 'rule', 'quote']);
  assert.equal(tree[0].level, 1);
  assert.equal(tree[1].children[0].text, 'Text line one line two');
  assert.deepEqual([tree[2].lang, tree[2].text], ['sh', '# not a heading']);
  assert.equal(tree[4].children[0].children[0].text, 'quoted more');
});

test('inline code, emphasis, links and images', () => {
  const nodes = inlines('Use `a_b` and **bold** with *it* then [docs](docs/mpc.md#limits) ![fig](img/x.png) <https://e.org> snake_case_name');
  assert.deepEqual(nodes.filter((node) => node.type !== 'text').map((node) => node.type), ['code', 'strong', 'em', 'link', 'image', 'link']);
  assert.equal(nodes.find((node) => node.type === 'link').href, 'docs/mpc.md#limits');
  assert.equal(nodes.find((node) => node.type === 'image').src, 'img/x.png');
  assert.ok(nodes.at(-1).text.includes('snake_case_name'));
  assert.deepEqual(inlines('a \\* b'), [{ type: 'text', text: 'a * b' }]);
});

test('lists nest by indentation and keep ordered starts', () => {
  const [list] = parse('1. one\n2. two\n   - child a\n   - child b\n3. three\n');
  assert.equal(list.ordered, true);
  assert.equal(list.items.length, 3);
  assert.deepEqual(list.items[1].map((block) => block.type), ['paragraph', 'list']);
  assert.equal(list.items[1][1].items.length, 2);
  const [bullets] = parse('- a\n- b\n\ntext');
  assert.equal(bullets.ordered, false);
});

test('tables parse header, alignment and escaped pipes', () => {
  const [table] = parse('| Name | Count |\n|:--|--:|\n| `a\\|b` | 3 |\n| x | 4 |\n');
  assert.equal(table.type, 'table');
  assert.deepEqual(table.align, ['left', 'right']);
  assert.equal(table.header[0][0].text, 'Name');
  assert.equal(table.rows.length, 2);
  assert.equal(table.rows[0][0][0].text, 'a|b');
});

test('standalone html images become images', () => {
  const [block] = parse('<p align="center">\n');
  assert.equal(block.type, 'paragraph');
  const [image] = parse('  <img src="docs/images/tracks.png" alt="Tracks" width="720">\n');
  assert.deepEqual(image.children[0], { type: 'image', alt: 'Tracks', src: 'docs/images/tracks.png' });
});

test('links resolve relative to the document and stay inside the repository', () => {
  assert.deepEqual(resolveLink('docs/mpc.md', 'localization.md#amcl'), { kind: 'doc', path: 'docs/localization.md', href: '#/docs?path=docs%2Flocalization.md&anchor=amcl' });
  assert.deepEqual(resolveLink('docs/mpc.md', '../f1tenth_mpc/src/a.cpp'), { kind: 'file', path: 'f1tenth_mpc/src/a.cpp', href: '#/repo/file?path=f1tenth_mpc%2Fsrc%2Fa.cpp' });
  assert.deepEqual(resolveLink('README.md', '#results'), { kind: 'anchor', anchor: 'results' });
  assert.deepEqual(resolveLink('README.md', 'https://example.org/x'), { kind: 'external', href: 'https://example.org/x' });
  assert.equal(resolveLink('README.md', '../outside.md'), null);
  assert.equal(resolveLink('README.md', 'mailto:a@b.c'), null);
  assert.equal(imageSource('docs/mpc.md', 'images/a b.png'), '/api/repo/raw?path=docs%2Fimages%2Fa%20b.png');
  assert.equal(imageSource('docs/mpc.md', 'https://x/y.png'), null);
});
