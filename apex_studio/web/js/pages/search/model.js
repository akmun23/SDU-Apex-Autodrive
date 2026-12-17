// Pure helpers for repository text search: match parts, snippets, grouping and filters.
import { languageOf } from '../../core/highlight.js';

export function matchParts(text, query) {
  const needle = query.toLowerCase();
  const haystack = text.toLowerCase();
  const parts = [];
  let cursor = 0;
  for (let hit = needle ? haystack.indexOf(needle) : -1; hit >= 0; hit = haystack.indexOf(needle, cursor)) {
    if (hit > cursor) parts.push({ text: text.slice(cursor, hit), hit: false });
    parts.push({ text: text.slice(hit, hit + needle.length), hit: true });
    cursor = hit + needle.length;
  }
  if (cursor < text.length) parts.push({ text: text.slice(cursor), hit: false });
  return parts;
}

// A long line is cut around its first match so the hit stays visible.
export function snippet(text, query, width = 160) {
  const line = text.trim();
  if (line.length <= width) return line;
  const hit = Math.max(0, line.toLowerCase().indexOf(query.toLowerCase()));
  const start = Math.max(0, Math.min(hit - Math.floor(width / 3), line.length - width));
  return `${start > 0 ? '…' : ''}${line.slice(start, start + width)}${start + width < line.length ? '…' : ''}`;
}

export const areaOf = (path) => (path.includes('/') ? path.slice(0, path.indexOf('/')) : 'repository root');
export const kindOf = (path) => {
  const language = languageOf(path);
  return language === 'text' ? 'other' : language;
};

function tally(results, key) {
  const counts = new Map();
  for (const result of results) counts.set(key(result.path), (counts.get(key(result.path)) ?? 0) + 1);
  return [...counts].map(([value, count]) => ({ value, count })).sort((a, b) => b.count - a.count || a.value.localeCompare(b.value));
}

export const facets = (results) => ({ areas: tally(results, areaOf), kinds: tally(results, kindOf) });

export function groupResults(results, { area = '', kind = '' } = {}) {
  const files = new Map();
  for (const result of results) {
    if ((area && areaOf(result.path) !== area) || (kind && kindOf(result.path) !== kind)) continue;
    files.set(result.path, [...(files.get(result.path) ?? []), result]);
  }
  return [...files].map(([path, lines]) => ({ path, lines }));
}
