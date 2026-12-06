// Pure ranking for the command palette: prefixes select a source, other text matches every source.

export const MODES = { '>': 'page', '/': 'file', '#': 'run' };
export const SECTIONS = [
  { kind: 'recent', label: 'Recent' }, { kind: 'page', label: 'Pages' }, { kind: 'component', label: 'Components' },
  { kind: 'doc', label: 'Documents' }, { kind: 'profile', label: 'Parameter profiles' }, { kind: 'run', label: 'Runs' },
  { kind: 'file', label: 'Files' }, { kind: 'search', label: 'Search' },
];
const OVERVIEW_LIMIT = 4;
const FOCUSED_LIMIT = 12;
const RECENT_LIMIT = 6;

export function parseQuery(raw) {
  const text = raw.trimStart();
  const mode = MODES[text[0]] ?? null;
  return { mode, term: (mode ? text.slice(1) : text).trim() };
}

export function fuzzyScore(text, query) {
  const label = text.toLowerCase();
  if (label.startsWith(query)) return 0;
  const at = label.indexOf(query);
  if (at >= 0) return 1 + at;
  let cursor = 0;
  let last = -1;
  for (const letter of query) {
    last = label.indexOf(letter, cursor);
    if (last < 0) return Infinity;
    cursor = last + 1;
  }
  return 100 + last + 1 - query.length;
}

const scoreOf = (item, term) => Math.min(fuzzyScore(item.label, term), item.detail ? fuzzyScore(item.detail, term) + 50 : Infinity);

export function matchPalette(items, query) {
  const term = query.trim().toLowerCase();
  return items.map((item) => ({ item, score: scoreOf(item, term) }))
    .filter(({ score }) => Number.isFinite(score)).sort((a, b) => a.score - b.score)
    .map(({ item }) => item);
}

export function pushRecent(recents, item) {
  const entry = { kind: item.kind, label: item.label, detail: item.detail, path: item.path, icon: item.icon };
  return [entry, ...recents.filter(({ path }) => path !== item.path)].slice(0, RECENT_LIMIT);
}

// Sections of options for the query. `files` are the server's ranked answers for the term, shown as they are.
export function arrange({ items, files = [], recents = [], raw }) {
  const { mode, term } = parseQuery(raw);
  const limit = mode ? FOCUSED_LIMIT : OVERVIEW_LIMIT;
  const sections = [];
  const add = (kind, options) => {
    if (options.length) sections.push({ ...SECTIONS.find((section) => section.kind === kind), items: options.slice(0, kind === 'page' && !mode ? 8 : limit) });
  };
  const of = (kind) => items.filter((item) => item.kind === kind);
  const wanted = (kind) => !mode || mode === kind;
  if (!term) {
    if (!mode) add('recent', recents);
    for (const kind of ['page', 'run']) if (wanted(kind)) add(kind, of(kind));
    return sections;
  }
  for (const { kind } of SECTIONS.slice(1, 6)) if (wanted(kind) && kind !== 'file') add(kind, matchPalette(of(kind), term.toLowerCase()));
  if (wanted('file')) add('file', files);
  if (!mode) add('search', [{ kind: 'search', label: `Search the repository for “${term}”`, path: `/search?q=${encodeURIComponent(term)}`, icon: 'search' }]);
  return sections;
}

export const flatten = (sections) => sections.flatMap(({ items }) => items);
