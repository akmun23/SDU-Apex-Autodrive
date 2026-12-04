// Markdown to a small block/inline tree (no DOM). Covers the subset the repository documents use:
// ATX headings, paragraphs, fenced code, block quotes, nested lists, tables, rules, and standalone <img> lines.

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([\w+-]*)/;
const HEADING = /^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$/;
const RULE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const LIST_ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const TABLE_DIVIDER = /^\s*\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)*\|?\s*$/;
const IMAGE_LINE = /^\s*(?:<p[^>]*>\s*)?(<img\b[^>]*>)\s*(?:<\/p>)?\s*$/i;

export function plainText(source) {
  return source.replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1').replaceAll('`', '').trim();
}

export function slug(source) {
  return plainText(source).toLowerCase().replace(/[^\p{L}\p{N}_\- ]/gu, '').replaceAll(' ', '-');
}

export function anchorsFor(headings) {
  const seen = new Map();
  return headings.map((text) => {
    const base = slug(text);
    const count = seen.get(base) ?? 0;
    seen.set(base, count + 1);
    return count ? `${base}-${count}` : base;
  });
}

function closing(text, from, marker) {
  const end = text.indexOf(marker, from);
  return end > from ? end : -1;
}

export function inlines(text) {
  const nodes = [];
  let plain = '';
  const flush = () => {
    if (plain) nodes.push({ type: 'text', text: plain });
    plain = '';
  };
  for (let index = 0; index < text.length;) {
    const char = text[index];
    if (char === '\\' && index + 1 < text.length && /[\\`*_{}[\]()#+\-.!|<>~]/.test(text[index + 1])) {
      plain += text[index + 1];
      index += 2;
    } else if (char === '`') {
      const ticks = /^`+/.exec(text.slice(index))[0];
      const end = text.indexOf(ticks, index + ticks.length);
      if (end < 0) {
        plain += ticks;
        index += ticks.length;
      } else {
        flush();
        nodes.push({ type: 'code', text: text.slice(index + ticks.length, end).replace(/^ (.*) $/, '$1') });
        index = end + ticks.length;
      }
    } else if ((char === '*' || char === '_') && text[index + 1] === char) {
      const end = closing(text, index + 2, char + char);
      if (end < 0) {
        plain += char + char;
        index += 2;
      } else {
        flush();
        nodes.push({ type: 'strong', children: inlines(text.slice(index + 2, end)) });
        index = end + 2;
      }
    } else if ((char === '*' || char === '_') && text[index + 1] !== ' '
        && (char === '*' || index === 0 || /[\s([{]/.test(text[index - 1]))) {
      const end = closing(text, index + 1, char);
      if (end < 0 || (char === '_' && /\w/.test(text[end + 1] ?? ''))) {
        plain += char;
        index += 1;
      } else {
        flush();
        nodes.push({ type: 'em', children: inlines(text.slice(index + 1, end)) });
        index = end + 1;
      }
    } else if (char === '!' && text[index + 1] === '[' || char === '[') {
      const image = char === '!';
      const open = image ? index + 1 : index;
      const label = closeBracket(text, open);
      const target = label < 0 ? null : /^\(\s*(<[^>]*>|[^\s)]+)(?:\s+"[^"]*")?\s*\)/.exec(text.slice(label + 1));
      if (!target) {
        plain += char;
        index += 1;
      } else {
        flush();
        const href = target[1].replace(/^<|>$/g, '');
        const inner = text.slice(open + 1, label);
        nodes.push(image ? { type: 'image', alt: inner, src: href } : { type: 'link', href, children: inlines(inner) });
        index = label + 1 + target[0].length;
      }
    } else if (char === '<') {
      const auto = /^<(https?:\/\/[^\s>]+)>/.exec(text.slice(index));
      if (auto) {
        flush();
        nodes.push({ type: 'link', href: auto[1], children: [{ type: 'text', text: auto[1] }] });
        index += auto[0].length;
      } else {
        plain += char;
        index += 1;
      }
    } else {
      plain += char;
      index += 1;
    }
  }
  flush();
  return nodes;
}

function closeBracket(text, open) {
  let depth = 0;
  for (let index = open; index < text.length; index += 1) {
    if (text[index] === '\\') index += 1;
    else if (text[index] === '[') depth += 1;
    else if (text[index] === ']' && --depth === 0) return index;
  }
  return -1;
}

function cells(line) {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  const result = [];
  let current = '';
  for (let index = 0; index < trimmed.length; index += 1) {
    if (trimmed[index] === '\\' && trimmed[index + 1] === '|') {
      current += '|';
      index += 1;
    } else if (trimmed[index] === '|') {
      result.push(current.trim());
      current = '';
    } else current += trimmed[index];
  }
  result.push(current.trim());
  return result;
}

function alignment(divider) {
  return cells(divider).map((cell) => (cell.startsWith(':') && cell.endsWith(':') ? 'center' : cell.endsWith(':') ? 'right' : cell.startsWith(':') ? 'left' : null));
}

function attribute(tag, name) {
  return new RegExp(`${name}\\s*=\\s*"([^"]*)"`, 'i').exec(tag)?.[1] ?? '';
}

function indentOf(line) {
  return line.length - line.trimStart().length;
}

export function parse(text) {
  return blocks(text.replace(/\r\n?/g, '\n').split('\n'));
}

function blocks(lines) {
  const out = [];
  let index = 0;
  const blank = (line) => !line.trim();
  while (index < lines.length) {
    const line = lines[index];
    if (blank(line)) {
      index += 1;
      continue;
    }
    const fence = FENCE.exec(line);
    if (fence) {
      const body = [];
      index += 1;
      while (index < lines.length && !(lines[index].trim().startsWith(fence[1]) && /^ {0,3}[`~]+\s*$/.test(lines[index]))) body.push(lines[index++]);
      index += 1;
      out.push({ type: 'code', lang: fence[2], text: body.join('\n') });
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      out.push({ type: 'heading', level: heading[1].length, source: heading[2], children: inlines(heading[2]) });
      index += 1;
      continue;
    }
    if (RULE.test(line)) {
      out.push({ type: 'rule' });
      index += 1;
      continue;
    }
    const image = IMAGE_LINE.exec(line);
    if (image) {
      out.push({ type: 'paragraph', children: [{ type: 'image', alt: attribute(image[1], 'alt'), src: attribute(image[1], 'src') }] });
      index += 1;
      continue;
    }
    if (/^\s*>/.test(line)) {
      const quote = [];
      while (index < lines.length && /^\s*>/.test(lines[index])) quote.push(lines[index++].replace(/^\s*> ?/, ''));
      out.push({ type: 'quote', children: blocks(quote) });
      continue;
    }
    if (line.includes('|') && index + 1 < lines.length && TABLE_DIVIDER.test(lines[index + 1]) && lines[index + 1].includes('-')) {
      const header = cells(line);
      const align = alignment(lines[index + 1]);
      index += 2;
      const rows = [];
      while (index < lines.length && !blank(lines[index]) && lines[index].includes('|')) rows.push(cells(lines[index++]));
      out.push({ type: 'table', align, header: header.map(inlines), rows: rows.map((row) => row.map(inlines)) });
      continue;
    }
    if (LIST_ITEM.test(line)) {
      const first = LIST_ITEM.exec(line);
      const base = first[1].length;
      const ordered = /\d/.test(first[2]);
      const items = [];
      while (index < lines.length) {
        const item = LIST_ITEM.exec(lines[index]);
        if (!item || item[1].length !== base) break;
        const body = [item[3]];
        index += 1;
        while (index < lines.length) {
          const next = lines[index];
          if (blank(next)) {
            const ahead = lines.slice(index + 1).find((candidate) => !blank(candidate));
            if (ahead !== undefined && indentOf(ahead) > base) {
              body.push('');
              index += 1;
              continue;
            }
            break;
          }
          if (indentOf(next) > base || (!LIST_ITEM.test(next) && !FENCE.test(next) && !HEADING.test(next) && indentOf(next) >= base && body.length)) {
            body.push(next.slice(Math.min(indentOf(next), base + 2)));
            index += 1;
          } else break;
        }
        items.push(blocks(body));
      }
      out.push({ type: 'list', ordered, start: ordered ? Number.parseInt(first[2], 10) : 1, items });
      continue;
    }
    const paragraph = [line.trim()];
    index += 1;
    while (index < lines.length && !blank(lines[index]) && !FENCE.test(lines[index]) && !HEADING.test(lines[index])
        && !RULE.test(lines[index]) && !/^\s*>/.test(lines[index]) && !LIST_ITEM.test(lines[index])
        && !(lines[index].includes('|') && TABLE_DIVIDER.test(lines[index + 1] ?? ''))) {
      paragraph.push(lines[index++].trim());
    }
    out.push({ type: 'paragraph', children: inlines(paragraph.join(' ')) });
  }
  return out;
}

function normalize(base, target) {
  const parts = base ? base.split('/').slice(0, -1) : [];
  for (const part of target.split('/')) {
    if (part === '..') {
      if (!parts.length) return null;
      parts.pop();
    } else if (part && part !== '.') parts.push(part);
  }
  return parts.join('/');
}

// Where a link inside the document at `base` (repository-relative path) leads in Studio.
export function resolveLink(base, href) {
  if (/^(?:[a-z][a-z0-9+.-]*:)/i.test(href)) return /^https?:/i.test(href) ? { kind: 'external', href } : null;
  if (href.startsWith('#')) return { kind: 'anchor', anchor: decodeURIComponent(href.slice(1)) };
  const [pathPart, fragment = ''] = href.split('#');
  const path = normalize(href.startsWith('/') ? '' : base, decodeURIComponent(pathPart));
  if (path === null || path === '') return null;
  const target = encodeURIComponent(path);
  if (path.toLowerCase().endsWith('.md')) {
    return { kind: 'doc', path, href: `#/docs?path=${target}${fragment ? `&anchor=${encodeURIComponent(fragment)}` : ''}` };
  }
  return { kind: 'file', path, href: `#/repo/file?path=${target}` };
}

export function imageSource(base, src) {
  if (/^(?:[a-z][a-z0-9+.-]*:)/i.test(src)) return null;
  const path = normalize(src.startsWith('/') ? '' : base, decodeURIComponent(src.split('#')[0]));
  return path ? `/api/repo/raw?path=${encodeURIComponent(path)}` : null;
}
