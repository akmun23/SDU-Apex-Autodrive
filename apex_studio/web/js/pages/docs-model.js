// Pure helpers for the document reader: index filtering and grouping, neighbours, outline depth, scroll-spy.

export const groupLabel = (group) => (group === 'root' ? 'Repository' : group);

export function filterDocs(docs, query) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return words.length ? docs.filter(({ title, path }) => words.every((word) => `${title} ${path}`.toLowerCase().includes(word))) : docs;
}

export function groupDocs(docs) {
  const groups = new Map();
  for (const doc of docs) groups.set(doc.group, [...(groups.get(doc.group) ?? []), doc]);
  return [...groups].map(([group, items]) => ({ group, label: groupLabel(group), items }));
}

export function neighbours(docs, path) {
  const index = docs.findIndex((doc) => doc.path === path);
  return index < 0 ? { previous: null, next: null } : { previous: docs[index - 1] ?? null, next: docs[index + 1] ?? null };
}

export function startDocument(docs) {
  return (docs.find(({ path }) => path === 'docs/workflows.md') ?? docs.find(({ path }) => path === 'docs/architecture.md') ?? docs.find(({ path }) => path === 'README.md') ?? docs[0])?.path ?? '';
}

// Headings down to level 3, indented relative to the shallowest level present.
export function outline(toc, deepest = 3) {
  const items = toc.filter(({ level }) => level <= deepest);
  const shallowest = Math.min(...items.map(({ level }) => level));
  return items.map(({ level, text, anchor }) => ({ anchor, text, depth: level - shallowest }));
}

// The heading the reader is in: the last one whose top edge is at or above `threshold`, else the first.
export function activeAnchor(headings, threshold) {
  let active = headings[0]?.anchor ?? null;
  for (const { anchor, top } of headings) {
    if (top <= threshold) active = anchor;
    else break;
  }
  return active;
}
