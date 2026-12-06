import assert from 'node:assert/strict';
import test from 'node:test';
import { languageOf, markMatches, matchLines, splitLines, tokenize } from '../js/core/highlight.js';

const kinds = (line) => line.map(([kind]) => kind);
const flat = (lines) => lines.map((line) => line.map(([, text]) => text).join(''));

test('languages follow file names and extensions', () => {
  assert.equal(languageOf('a/b/CMakeLists.txt'), 'cmake');
  assert.equal(languageOf('docker/Dockerfile.dev'), 'shell');
  assert.equal(languageOf('x/y.cu'), 'cpp');
  assert.equal(languageOf('x/y.launch.py'), 'python');
  assert.equal(languageOf('maps/practice.pgm'), 'image');
  assert.equal(languageOf('f1tenth_planning/launch/x.launch'), 'xml');
  assert.equal(languageOf('notes'), 'text');
});

test('every token list reassembles to its source text', () => {
  const samples = {
    python: 'import os\n@cache\ndef run(x: int = 3):\n    """Doc\n    more"""\n    return f"{x}" + \'a\'  # note\n',
    cpp: '#include <vector>\n/* block\n   comment */ int main() { return 0x1F + 2.5f; } // tail\n',
    yaml: '/**:\n  ros__parameters:\n    gain: 1.5  # tune\n    - name: "x"\n',
    json: '{"a": [1, 2.5e3, true], "b": null}\n',
    shell: '#!/bin/sh\nset -eu\nname="$HOME/x"  # comment\n',
    cmake: 'add_executable(solver src/a.cpp)\ntarget_link_libraries(solver PRIVATE ${DEPS})\n',
    msg: '# Drive command\nstd_msgs/Header header\nuint8 MODE_STOP=0\nfloat64[<=3] tail\n',
    css: ':root { --a: #fff; }\n.card { color: red; /* x */ }\n',
    html: '<div class="a"><!-- c --><img src="x.png"></div>\n',
    markdown: '# Title\n\n- item with `code` and **bold**\n```py\nx = 1\n```\n',
  };
  for (const [language, text] of Object.entries(samples)) {
    assert.deepEqual(flat(tokenize(text, language)), splitLines(text), language);
  }
});

test('python tokens carry keywords, strings, comments, numbers and multi-line strings', () => {
  const lines = tokenize('def run(x):\n    """Doc\n    more"""\n    return 3  # note\n', 'python');
  assert.deepEqual(lines[0].slice(0, 2), [['kw', 'def'], ['plain', ' ']]);
  assert.ok(lines[0].some(([kind, text]) => kind === 'fn' && text === 'run'));
  assert.deepEqual(kinds(lines[1]).filter((kind) => kind !== 'plain'), ['str']);
  assert.deepEqual(lines[2].map(([kind]) => kind), ['str']);
  assert.deepEqual(lines[3].filter(([kind]) => kind !== 'plain').map(([kind]) => kind), ['kw', 'num', 'com']);
});

test('c++ block comments span lines and directives are keywords', () => {
  const lines = tokenize('#include <a>\n/* one\ntwo */ int x;\n', 'cpp');
  assert.deepEqual(lines[0][0], ['kw', '#include']);
  assert.deepEqual(lines[1], [['com', '/* one']]);
  assert.deepEqual(lines[2][0], ['com', 'two */']);
  assert.ok(lines[2].some(([kind, text]) => kind === 'ty' && text === 'int'));
});

test('yaml and json mark keys, json strings stay strings', () => {
  const yaml = tokenize('node:\n  gain: 1.5\n  - item: "x"\n', 'yaml');
  assert.deepEqual(yaml[0][0], ['key', 'node']);
  assert.deepEqual(yaml[1].filter(([kind]) => kind !== 'plain'), [['key', 'gain'], ['num', '1.5']]);
  assert.deepEqual(yaml[2].filter(([kind]) => kind !== 'plain'), [['key', 'item'], ['str', '"x"']]);
  const json = tokenize('{"a": "b", "c": [1, true]}', 'json')[0];
  assert.deepEqual(json.filter(([kind]) => kind !== 'plain').map(([kind]) => kind), ['key', 'str', 'key', 'num', 'kw']);
});

test('shell comments only start a word and variables are typed', () => {
  const [line] = tokenize('echo a#b $HOME # real', 'shell');
  assert.ok(line.some(([kind, text]) => kind === 'ty' && text === '$HOME'));
  assert.deepEqual(line.at(-1), ['com', '# real']);
  assert.ok(!line.some(([kind, text]) => kind === 'com' && text.startsWith('#b')));
});

test('unknown languages and csv are plain, blank lines stay empty', () => {
  assert.deepEqual(tokenize('a,b\n\nc', 'csv'), [[['plain', 'a,b']], [], [['plain', 'c']]]);
  assert.deepEqual(splitLines('a\r\nb\n'), ['a', 'b']);
});

test('match marking splits tokens at every case-insensitive occurrence', () => {
  const marked = markMatches([['kw', 'def'], ['plain', ' Run run']], 'run');
  assert.deepEqual(marked, [['kw', 'def'], ['plain', ' '], ['plain', 'Run', true], ['plain', ' '], ['plain', 'run', true]]);
  const across = markMatches([['kw', 'ab'], ['str', 'cd']], 'bc');
  assert.deepEqual(across, [['kw', 'a'], ['kw', 'b', true], ['str', 'c', true], ['str', 'd']]);
  const untouched = [['plain', 'x']];
  assert.equal(markMatches(untouched, ''), untouched);
  assert.deepEqual(matchLines(['One', 'two', 'ONE more'], 'one'), [0, 2]);
});
