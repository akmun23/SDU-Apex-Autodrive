// Dependency-free syntax tokenizer. `tokenize(text, language)` returns one token list per line;
// a token is [kind, text] with kind one of plain, kw, ty, fn, str, num, com, key.

const words = (text) => new Set(text.split(' '));

const C_KEYWORDS = words('alignas alignof asm auto break case catch class const constexpr continue default delete do else enum explicit export extern false final for friend goto if inline namespace new noexcept nullptr operator override private protected public register return sizeof static static_assert struct switch template this throw true try typedef typename union using virtual volatile while __global__ __device__ __host__ __shared__ #include #define #ifdef #ifndef #endif #if #else #pragma');
const C_TYPES = words('bool char double float int long short signed unsigned void size_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t string vector map set array Eigen std');
const CS_KEYWORDS = words('abstract as base bool break case catch class const continue default delegate do else enum event false finally for foreach if in interface internal is namespace new null out override private protected public readonly ref return sealed static struct switch this throw true try using var virtual void while');
const JS_KEYWORDS = words('async await break case catch class const continue default delete do else export extends false finally for from function if import in instanceof let new null of return static super switch this throw true try typeof undefined var void while yield');
const PY_KEYWORDS = words('and as assert async await break class continue def del elif else except finally for from global if import in is lambda None nonlocal not or pass raise return try while with yield True False self cls match case');
const PY_TYPES = words('int float str bool list dict set tuple bytes object Path Any');
const SH_KEYWORDS = words('if then else elif fi for in do done while until case esac function return exit export local readonly set unset source shift break continue trap');
const CMAKE_KEYWORDS = words('if else elseif endif foreach endforeach while endwhile function endfunction macro endmacro return PRIVATE PUBLIC INTERFACE REQUIRED COMPONENTS NAME COMMAND DESTINATION TARGETS FILES DIRECTORY ON OFF TRUE FALSE AND OR NOT STREQUAL EQUAL');
const MSG_TYPES = words('bool byte char float32 float64 int8 uint8 int16 uint16 int32 uint32 int64 uint64 string wstring time duration');
const CSS_AT = /^@[\w-]+/;

const SPECS = {
  python: { line: ['#'], strings: ['"""', "'''", '"', "'"], keywords: PY_KEYWORDS, types: PY_TYPES, decorator: true },
  cpp: { line: ['//'], block: [['/*', '*/']], strings: ['"', "'"], keywords: C_KEYWORDS, types: C_TYPES, directive: true },
  csharp: { line: ['//'], block: [['/*', '*/']], strings: ['"', "'"], keywords: CS_KEYWORDS, types: C_TYPES },
  js: { line: ['//'], block: [['/*', '*/']], strings: ['"', "'", '`'], keywords: JS_KEYWORDS, types: new Set() },
  shell: { line: ['#'], strings: ['"', "'"], keywords: SH_KEYWORDS, types: new Set(), variables: true },
  cmake: { line: ['#'], strings: ['"'], keywords: CMAKE_KEYWORDS, types: new Set(), variables: true, callsAnyCase: true },
  yaml: { line: ['#'], strings: ['"', "'"], keywords: words('true false null yes no'), types: new Set(), keys: true },
  json: { line: [], strings: ['"'], keywords: words('true false null'), types: new Set(), keys: true },
  msg: { line: ['#'], strings: [], keywords: new Set(), types: MSG_TYPES, leadingType: true },
  css: { line: [], block: [['/*', '*/']], strings: ['"', "'"], keywords: new Set(), types: new Set(), keys: true, cssAt: true },
  xml: { line: [], block: [['<!--', '-->']], strings: ['"', "'"], keywords: new Set(), types: new Set(), tags: true },
};
SPECS.html = SPECS.xml;

const BY_EXTENSION = {
  py: 'python', pyi: 'python', cpp: 'cpp', cc: 'cpp', cxx: 'cpp', hpp: 'cpp', hh: 'cpp', h: 'cpp', c: 'cpp', cu: 'cpp', cuh: 'cpp',
  cs: 'csharp', js: 'js', mjs: 'js', ts: 'js', cmake: 'cmake', sh: 'shell', bash: 'shell', yaml: 'yaml', yml: 'yaml',
  json: 'json', msg: 'msg', srv: 'msg', action: 'msg', css: 'css', html: 'html', htm: 'html', xml: 'xml', launch: 'xml',
  md: 'markdown', csv: 'csv', txt: 'text',
};
const BY_NAME = { 'CMakeLists.txt': 'cmake', Dockerfile: 'shell', 'package.xml': 'xml' };
const IMAGES = new Set(['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'avif', 'pgm', 'ppm', 'pbm', 'svg']);

export function languageOf(path) {
  const name = path.split('/').pop();
  if (BY_NAME[name]) return BY_NAME[name];
  if (name.startsWith('Dockerfile')) return 'shell';
  const extension = name.includes('.') ? name.split('.').pop().toLowerCase() : '';
  if (IMAGES.has(extension)) return 'image';
  return BY_EXTENSION[extension] ?? 'text';
}

const NUMBER = /^(?:0[xX][0-9a-fA-F]+|\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?[fFuUlL]*|\.\d+(?:[eE][+-]?\d+)?)/;
const IDENT = /^[A-Za-z_][\w-]*/;
const CPP_IDENT = /^[#A-Za-z_][\w:]*/;

function push(tokens, kind, text) {
  if (!text) return;
  const last = tokens[tokens.length - 1];
  if (last && last[0] === kind) last[1] += text;
  else tokens.push([kind, text]);
}

function wordKind(word, spec, rest) {
  if (spec.keywords.has(word)) return 'kw';
  if (spec.types.has(word)) return 'ty';
  if (/^\s*\(/.test(rest) && (spec.callsAnyCase || /^[A-Za-z_]/.test(word))) return 'fn';
  return 'plain';
}

function endOfString(line, start, quote) {
  if (quote.length === 3) {
    const end = line.indexOf(quote, start + 3);
    return end < 0 ? -1 : end + 3;
  }
  for (let index = start + 1; index < line.length; index += 1) {
    if (line[index] === '\\') index += 1;
    else if (line[index] === quote) return index + 1;
  }
  return -1;
}

function scanLine(line, spec, state, language) {
  const tokens = [];
  let index = 0;
  if (state.block) {
    const end = line.indexOf(state.block, 0);
    if (end < 0) return { tokens: [['com', line]], state };
    push(tokens, 'com', line.slice(0, end + state.block.length));
    index = end + state.block.length;
    state = {};
  } else if (state.string) {
    const end = line.indexOf(state.string);
    if (end < 0) return { tokens: [['str', line]], state };
    push(tokens, 'str', line.slice(0, end + state.string.length));
    index = end + state.string.length;
    state = {};
  }
  if (spec.keys && index === 0 && language !== 'json' && language !== 'css') {
    const key = /^(\s*(?:-\s+)*)((?:"[^"]*"|'[^']*'|[\w.\-/@]+))(\s*:)(?=\s|$)/.exec(line);
    if (key) {
      push(tokens, 'plain', key[1]);
      push(tokens, 'key', key[2]);
      push(tokens, 'plain', key[3]);
      index = key[0].length;
    }
  }
  if (spec.leadingType && index === 0) {
    const leading = /^(\s*)([\w/]+(?:\[[^\]]*\])?)(\s+)(\w+)/.exec(line);
    if (leading && !line.trimStart().startsWith('#')) {
      push(tokens, 'plain', leading[1]);
      push(tokens, 'ty', leading[2]);
      push(tokens, 'plain', leading[3]);
      push(tokens, /^[A-Z0-9_]+$/.test(leading[4]) ? 'num' : 'key', leading[4]);
      index = leading[0].length;
    }
  }
  while (index < line.length) {
    const rest = line.slice(index);
    const char = line[index];
    const comment = spec.line.find((marker) => rest.startsWith(marker)
      && (marker !== '#' || language !== 'shell' || index === 0 || /\s/.test(line[index - 1])));
    if (comment) {
      push(tokens, 'com', rest);
      break;
    }
    const block = spec.block?.find(([open]) => rest.startsWith(open));
    if (block) {
      const end = line.indexOf(block[1], index + block[0].length);
      if (end < 0) {
        push(tokens, 'com', rest);
        state = { block: block[1] };
        break;
      }
      push(tokens, 'com', line.slice(index, end + block[1].length));
      index = end + block[1].length;
      continue;
    }
    const quote = spec.strings.find((candidate) => rest.startsWith(candidate));
    if (quote) {
      const end = endOfString(line, index, quote);
      if (end < 0) {
        push(tokens, 'str', rest);
        if (quote.length === 3 || quote === '`') state = { string: quote };
        break;
      }
      const isKey = spec.keys && language === 'json' && /^\s*:/.test(line.slice(end));
      push(tokens, isKey ? 'key' : 'str', line.slice(index, end));
      index = end;
      continue;
    }
    if (spec.tags && char === '<') {
      const tag = /^<\/?[\w:.-]+/.exec(rest);
      if (tag) {
        push(tokens, 'kw', tag[0]);
        index += tag[0].length;
        continue;
      }
    }
    if (spec.tags) {
      const attribute = /^[\w:.-]+(?==)/.exec(rest);
      if (attribute) {
        push(tokens, 'ty', attribute[0]);
        index += attribute[0].length;
        continue;
      }
    }
    if (spec.cssAt && char === '@') {
      const at = CSS_AT.exec(rest);
      if (at) {
        push(tokens, 'kw', at[0]);
        index += at[0].length;
        continue;
      }
    }
    if (spec.cssAt) {
      const property = /^[\w-]+(?=\s*:(?!:))/.exec(rest);
      if (property && !/^\s*[{,]/.test(line.slice(0, index))) {
        push(tokens, 'key', property[0]);
        index += property[0].length;
        continue;
      }
    }
    if (spec.variables && char === '$') {
      const variable = /^\$(?:\{[^}]*\}|\w+|[@#?*!$])/.exec(rest);
      if (variable) {
        push(tokens, 'ty', variable[0]);
        index += variable[0].length;
        continue;
      }
    }
    if (spec.decorator && char === '@' && /^@[A-Za-z_]/.test(rest)) {
      const decorator = /^@[\w.]+/.exec(rest);
      push(tokens, 'ty', decorator[0]);
      index += decorator[0].length;
      continue;
    }
    const previous = line[index - 1];
    if (/\d|\./.test(char) && !(previous && /[\w]/.test(previous))) {
      const number = NUMBER.exec(rest);
      if (number) {
        push(tokens, 'num', number[0]);
        index += number[0].length;
        continue;
      }
    }
    const word = (spec.directive ? CPP_IDENT : IDENT).exec(rest);
    if (word) {
      push(tokens, wordKind(word[0], spec, rest.slice(word[0].length)), word[0]);
      index += word[0].length;
      continue;
    }
    push(tokens, 'plain', char);
    index += 1;
  }
  return { tokens, state };
}

function scanMarkdown(lines) {
  let fence = '';
  return lines.map((line) => {
    const marker = /^ {0,3}(`{3,}|~{3,})/.exec(line);
    if (marker) {
      fence = fence ? '' : marker[1][0];
      return [['com', line]];
    }
    if (fence) return [['str', line]];
    if (/^ {0,3}#{1,6}\s/.test(line)) return [['kw', line]];
    if (/^\s*>/.test(line)) return [['com', line]];
    const tokens = [];
    const bullet = /^(\s*(?:[-*+]|\d+[.)])\s+)(.*)$/.exec(line);
    let rest = line;
    if (bullet) {
      push(tokens, 'ty', bullet[1]);
      rest = bullet[2];
    }
    const pattern = /`[^`]*`|\*\*[^*]+\*\*|\[[^\]]*\]\([^)]*\)/g;
    let last = 0;
    for (const match of rest.matchAll(pattern)) {
      push(tokens, 'plain', rest.slice(last, match.index));
      push(tokens, match[0][0] === '`' ? 'str' : match[0][0] === '[' ? 'fn' : 'kw', match[0]);
      last = match.index + match[0].length;
    }
    push(tokens, 'plain', rest.slice(last));
    return tokens.length ? tokens : [];
  });
}

export function splitLines(text) {
  const lines = text.split('\n');
  if (lines.length && lines[lines.length - 1] === '') lines.pop();
  return lines.map((line) => (line.endsWith('\r') ? line.slice(0, -1) : line));
}

export function tokenize(text, language) {
  const lines = splitLines(text);
  if (language === 'markdown') return scanMarkdown(lines);
  const spec = SPECS[language];
  if (!spec) return lines.map((line) => (line ? [['plain', line]] : []));
  let state = {};
  return lines.map((line) => {
    const result = scanLine(line, spec, state, language);
    state = result.state;
    return result.tokens;
  });
}

// Splits tokens so the text matches of `query` (case-insensitive) become separate [kind, text, true] parts.
export function markMatches(tokens, query) {
  if (!query) return tokens;
  const needle = query.toLowerCase();
  const text = tokens.map(([, part]) => part).join('').toLowerCase();
  const starts = [];
  for (let from = text.indexOf(needle); from >= 0; from = text.indexOf(needle, from + needle.length)) starts.push(from);
  if (!starts.length) return tokens;
  const result = [];
  let offset = 0;
  let cursor = 0;
  for (const [kind, part] of tokens) {
    let position = 0;
    while (position < part.length) {
      const absolute = offset + position;
      while (cursor < starts.length && starts[cursor] + needle.length <= absolute) cursor += 1;
      const start = starts[cursor];
      if (start !== undefined && start <= absolute) {
        const length = Math.min(part.length - position, start + needle.length - absolute);
        result.push([kind, part.slice(position, position + length), true]);
        position += length;
      } else {
        const length = start === undefined ? part.length - position : Math.min(part.length - position, start - absolute);
        result.push([kind, part.slice(position, position + length)]);
        position += length;
      }
    }
    offset += part.length;
  }
  return result;
}

export function matchLines(lines, query) {
  if (!query) return [];
  const needle = query.toLowerCase();
  const found = [];
  lines.forEach((line, index) => { if (line.toLowerCase().includes(needle)) found.push(index); });
  return found;
}
