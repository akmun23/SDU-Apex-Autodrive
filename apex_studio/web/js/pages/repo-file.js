import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { languageOf } from '../core/highlight.js';
import { icon } from '../core/icons.js';
import { trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { codeView } from '../ui/code-view.js';
import { empty } from '../ui/empty.js';
import { renderMarkdown } from '../ui/markdown-view.js';
import { skeleton } from '../ui/skeleton.js';
import { table } from '../ui/table.js';
import { tabs } from '../ui/tabs.js';
import { breadcrumbs, fileHref, formatSize, isRacelineCsv, lineRange, parseCsv, vscodeUri } from './repo-model.js';

const INLINE_IMAGES = new Set(['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'avif']);
const LANGUAGE_NAMES = { cpp: 'C/C++', csharp: 'C#', js: 'JavaScript', python: 'Python', shell: 'Shell', cmake: 'CMake', yaml: 'YAML', json: 'JSON',
  msg: 'ROS IDL', css: 'CSS', html: 'HTML', xml: 'XML', markdown: 'Markdown', csv: 'CSV', text: 'Text' };

let rootPromise;
export function repositoryRoot() {
  rootPromise ??= api.get('/api/repo/components').then((payload) => payload.root).catch(() => {
    rootPromise = null;
    return null;
  });
  return rootPromise;
}

export const rawHref = (path) => `/api/repo/raw?path=${encodeURIComponent(path)}`;

function crumbs(path, current) {
  return h('nav', { class: 'repo-crumbs', 'aria-label': 'Path' },
    h('a', { href: '#/repo/file?path=' }, 'repository'),
    breadcrumbs(path).flatMap(({ name, path: target, last }) => [h('span', { 'aria-hidden': 'true' }, '/'),
      last && current === 'file' ? h('strong', null, name) : h('a', { href: fileHref(target) }, name)]));
}

function copyPath(path) {
  return button({ label: 'Copy path', icon: 'copy', size: 'small', onclick: async () => {
    try {
      await navigator.clipboard.writeText(path);
      toast('Path copied.');
    } catch {
      toast('The browser blocked clipboard access.', 'warn');
    }
  } });
}

function directoryView(path, entries) {
  const rows = entries.map((entry) => ({ ...entry, path: path ? `${path}/${entry.name}` : entry.name }));
  return table({
    columns: [
      { key: 'name', label: 'Name', render: (name, row) => h('a', { class: 'table-link repo-entry', href: fileHref(row.path) },
        icon(row.type === 'dir' ? 'layers' : 'code', 15), name, row.type === 'dir' ? '/' : '') },
      { key: 'language', label: 'Type', render: (language) => language ?? '' },
      { key: 'size', label: 'Size', numeric: true, render: (size, row) => (row.type === 'dir' ? '' : formatSize(size)) },
    ],
    rows, empty: h('p', { class: 'table-empty' }, 'This folder is empty.'),
  });
}

function csvView(path, text, racelines) {
  const csv = parseCsv(text);
  const line = isRacelineCsv(csv.header) ? racelines.find((item) => item.path === path) : null;
  const shown = table({
    columns: csv.header.map((name, index) => ({ key: `c${index}`, label: name || `column ${index + 1}`, numeric: csv.numeric[index], sortable: false })),
    rows: csv.rows.map((row) => Object.fromEntries(csv.header.map((_, index) => [`c${index}`, row[index] ?? '']))),
    sort: false,
  });
  return h('div', { class: 'repo-csv' },
    h('p', { class: 'secondary' }, `${csv.total} rows${csv.total > csv.rows.length ? ` · first ${csv.rows.length} shown` : ''}`,
      line ? [' · ', h('a', { href: `#/maps/${encodeURIComponent(line.map_id ?? 'practice')}?lines=${encodeURIComponent(line.id)}` }, 'Open in Maps & lines')] : null),
    shown);
}

async function viewer({ path, range, onRange, signal, compact }) {
  const root = h('div', { class: 'repo-viewer' });
  let reveal = () => {};
  const language = languageOf(path);
  const extension = path.includes('.') ? path.split('.').pop().toLowerCase() : '';
  const [vsRoot, record] = await Promise.all([repositoryRoot(), api.get(`/api/repo/file?path=${encodeURIComponent(path)}`, { signal }).catch((error) => error)]);
  if (record.code === 'not_a_file' || (path === '' && record.status)) {
    const listing = await api.get(`/api/repo/tree?path=${encodeURIComponent(path)}`, { signal });
    root.append(h('header', { class: 'repo-file-head' }, crumbs(path, 'dir'), h('div', { class: 'repo-file-meta' }, badge('Folder'), badge(`${listing.entries.length} entries`))),
      directoryView(path, listing.entries));
    return { el: root };
  }
  if (record instanceof Error) throw record;
  const facts = [badge(formatSize(record.size)), record.lines ? badge(`${record.lines} lines`) : null,
    badge(LANGUAGE_NAMES[language] ?? (language === 'image' ? 'Image' : 'File'))];
  const link = (label, href, props) => h('a', { class: 'button button-small', href, ...props }, label);
  const actions = h('div', { class: 'repo-file-actions' }, copyPath(path),
    vsRoot ? link('Open in VS Code', vscodeUri(vsRoot, path, range?.start)) : null,
    link('Raw', rawHref(path), { download: path.split('/').pop() }));
  root.append(h('header', { class: 'repo-file-head' }, crumbs(path, 'file'), h('div', { class: 'repo-file-meta' }, facts, actions)));
  const body = h('div', { class: 'repo-file-body' });
  root.append(body);
  if (record.truncated) {
    body.append(empty({ icon: 'warning', title: 'File too large to preview', text: `${formatSize(record.size)} exceeds the preview limit. Download the raw file instead.` }));
  } else if (language === 'image' || record.binary) {
    body.append(INLINE_IMAGES.has(extension)
      ? h('img', { class: 'repo-image', src: rawHref(path), alt: path })
      : empty({ icon: 'box', title: 'Binary file', text: `${formatSize(record.size)} · no text preview is available.` }));
  } else {
    const code = () => codeView({ text: record.text, language, range, onSelect: onRange, compact });
    const alternate = language === 'markdown' || language === 'csv';
    const views = { source: null, rendered: null };
    reveal = () => views.source?.reveal();
    const show = (kind) => {
      if (kind === 'rendered' && !views.rendered) {
        views.rendered = language === 'markdown'
          ? h('article', { class: 'repo-markdown' }, renderMarkdown(record.text, { path }).el)
          : h('div', null, skeleton({ lines: 3 }));
        if (language === 'csv') {
          api.get('/api/racelines', { signal }).then(({ racelines }) => views.rendered.replaceChildren(csvView(path, record.text, racelines)),
            () => views.rendered.replaceChildren(csvView(path, record.text, [])));
        }
      }
      if (kind === 'source' && !views.source) views.source = code();
      const view = kind === 'source' ? views.source : views.rendered;
      body.querySelector('.repo-source-slot')?.replaceChildren(view.el ?? view);
      if (kind === 'source') views.source.reveal();
    };
    if (alternate) {
      body.append(tabs({ items: [{ id: 'rendered', label: language === 'csv' ? 'Table' : 'Rendered' }, { id: 'source', label: 'Source' }], active: 'rendered', onChange: show }));
    }
    body.append(h('div', { class: 'repo-source-slot' }));
    show(alternate ? 'rendered' : 'source');
  }
  return { el: root, reveal };
}

// A file or folder inside the page (also used by the component Files tab).
export function fileViewer({ path, range, onRange, signal, compact = false }) {
  const host = h('div', { class: 'repo-viewer-host' }, skeleton({ lines: 6, label: 'Loading file' }));
  const loaded = viewer({ path, range, onRange, signal, compact }).then(({ el, reveal }) => {
    if (signal.aborted) return;
    host.replaceChildren(el);
    reveal?.();
  }, (error) => {
    if (!signal.aborted) host.replaceChildren(empty({ icon: 'warning', title: 'File unavailable', text: error.message }));
  });
  return { el: host, loaded };
}

export default function repoFile({ query, signal, setTitle }) {
  const path = query.get('path') ?? '';
  setTitle(path ? path.split('/').pop() : 'Repository files');
  const initial = query.has('line') ? lineRange(query, Number.MAX_SAFE_INTEGER) : null;
  const onRange = (range) => history.replaceState(null, '', fileHref(path, range.start, range.end));
  const view = fileViewer({ path, range: initial, onRange, signal });
  trackReady(signal, view.loaded);
  return h('div', { class: 'repo-page repo-file-page' }, view.el);
}
