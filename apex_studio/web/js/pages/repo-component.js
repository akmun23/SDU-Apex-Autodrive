import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { formatNumber } from '../core/format.js';
import { icon } from '../core/icons.js';
import { trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { empty } from '../ui/empty.js';
import { renderMarkdown } from '../ui/markdown-view.js';
import { skeleton } from '../ui/skeleton.js';
import { table } from '../ui/table.js';
import { tabs } from '../ui/tabs.js';
import { componentIcons, languageBar } from './repo-parts.js';
import { fileViewer } from './repo-file.js';
import { applicableTabs, fileHref, formatSize, interfaceSections, lineRange, resolveTab } from './repo-model.js';

const pathLink = (path, line) => h('a', { class: 'table-link mono', href: fileHref(path, line) }, path);
const plain = { sort: false };

function copyButton(label, text) {
  return button({ label, icon: 'copy', size: 'small', onclick: async () => {
    try {
      await navigator.clipboard.writeText(text);
      toast('Copied.');
    } catch {
      toast('The browser blocked clipboard access.', 'warn');
    }
  } });
}

function facts(entries) {
  return h('dl', { class: 'run-facts repo-facts' }, entries.filter(Boolean).flatMap(([name, value]) => [h('dt', null, name), h('dd', null, value)]));
}

// --- tabs --------------------------------------------------------------------------------------------------------------

function overview(detail, components) {
  const readme = detail.readme
    ? card({ title: 'README', subtitle: detail.readme.path, actions: h('a', { class: 'button button-small', href: fileHref(detail.readme.path) }, 'Open file'),
      body: h('article', { class: 'repo-markdown' }, renderMarkdown(detail.readme.text, { path: detail.readme.path }).el) })
    : card({ title: 'README', body: h('p', { class: 'secondary' }, 'This component has no README.') });
  const related = detail.links.map((id) => components.find((item) => item.id === id)).filter(Boolean);
  const entrypoints = detail.entrypoints.length ? h('ul', { class: 'repo-rows' }, detail.entrypoints.map(({ kind, name, path }) =>
    h('li', null, h('span', { class: 'repo-row-head' }, badge(kind), h('strong', null, name)), pathLink(path)))) : null;
  const top = detail.top_files.length ? h('ul', { class: 'repo-rows' }, [...detail.top_files].sort((left, right) => right.lines - left.lines).map(({ path, lines, summary }) =>
    h('li', null, pathLink(path), h('span', { class: 'secondary' }, `${formatNumber(lines)} ${lines === 1 ? 'line' : 'lines'}${summary ? ` · ${summary}` : ''}`)))) : null;
  return h('div', { class: 'repo-overview' }, h('div', { class: 'repo-main' }, readme),
    h('div', { class: 'repo-side' },
      card({ title: 'Facts', body: facts([['Path', pathLink(detail.path)], ['Kind', detail.kind], ['Files', formatNumber(detail.stats.files)],
        ['Test files', formatNumber(detail.tests.files)], detail.tests.command ? ['Test command', h('code', null, detail.tests.command)] : null]) }),
      related.length ? card({ title: 'Connected to', body: h('div', { class: 'repo-chips' }, related.map((item) => h('a', { class: 'repo-chip-link', href: `#/repo/${item.id}` },
        icon(componentIcons[item.id] ?? 'box', 15), item.name))) }) : null,
      entrypoints ? card({ title: 'Entry points', body: entrypoints }) : null,
      top ? card({ title: 'Largest source files', body: top }) : null));
}

function fileTree(root, onOpen, signal) {
  const host = h('ul', { class: 'repo-tree', role: 'tree' });
  async function expand(item, path) {
    const slot = item.querySelector(':scope > ul');
    if (slot) {
      slot.hidden = !slot.hidden;
      item.setAttribute('aria-expanded', String(!slot.hidden));
      return;
    }
    const list = h('ul', { role: 'group' }, h('li', { class: 'secondary' }, 'Loading…'));
    item.append(list);
    item.setAttribute('aria-expanded', 'true');
    try {
      const { entries } = await api.get(`/api/repo/tree?path=${encodeURIComponent(path)}`, { signal });
      list.replaceChildren(...entries.map((entry) => node(entry, `${path}/${entry.name}`)));
    } catch (error) {
      list.replaceChildren(h('li', { class: 'secondary' }, error.message));
    }
  }
  function node(entry, path) {
    const item = h('li', { role: 'treeitem', dataset: { path } });
    const label = h('button', { class: 'repo-tree-item', type: 'button', onclick: () => (entry.type === 'dir' ? expand(item, path) : onOpen(path)) },
      icon(entry.type === 'dir' ? 'chevron' : 'code', 14), entry.name);
    item.append(label);
    return item;
  }
  api.get(`/api/repo/tree?path=${encodeURIComponent(root)}`, { signal }).then(({ entries }) => {
    host.replaceChildren(...entries.map((entry) => node(entry, `${root}/${entry.name}`)));
  }, (error) => host.replaceChildren(h('li', { class: 'secondary' }, error.message)));
  return host;
}

function files(detail, query, signal, navigate) {
  const path = query.get('path');
  const open = (target) => navigate(`/repo/${detail.id}/files?path=${encodeURIComponent(target)}`);
  const pane = h('div', { class: 'repo-pane' });
  if (path) {
    const viewer = fileViewer({ path, range: query.has('line') ? lineRange(query, Number.MAX_SAFE_INTEGER) : null, signal, compact: true,
      onRange: (range) => history.replaceState(null, '', `#/repo/${detail.id}/files?path=${encodeURIComponent(path)}&line=${range.start}&end=${range.end}`) });
    trackReady(signal, viewer.loaded);
    pane.append(viewer.el);
  } else pane.append(empty({ icon: 'code', title: 'Choose a file', text: 'Pick a file in the tree to read it with syntax highlighting.' }));
  return h('div', { class: 'repo-files' },
    h('aside', { class: 'repo-tree-pane surface', 'aria-label': 'File tree' }, fileTree(detail.path, open, signal)), pane);
}

function config(detail, query, signal) {
  const profiles = detail.interfaces.profiles ?? [];
  const selected = query.get('path');
  const picker = detail.configs.length ? table({
    columns: [{ key: 'path', label: 'File', render: (path) => h('a', { class: 'table-link mono', href: `#/repo/${detail.id}/config?path=${encodeURIComponent(path)}` }, path) },
      { key: 'kind', label: 'Format', render: (kind) => badge(kind === 'ros_params' ? 'ROS parameters' : kind.toUpperCase()) },
      { key: 'edit', label: '', sortable: false, render: (_, row) => {
        const profile = profiles.find((item) => item.path === row.path);
        return profile ? h('a', { class: 'button button-small', href: `#/params?profile=${encodeURIComponent(profile.id)}` }, icon('sliders', 15), 'Tune in Controller') : '';
      } }],
    rows: detail.configs.map((item) => ({ ...item, edit: null })), ...plain,
  }) : null;
  const viewer = selected && detail.configs.some((item) => item.path === selected) ? fileViewer({ path: selected, signal, compact: true }) : null;
  if (viewer) trackReady(signal, viewer.loaded);
  return h('div', { class: 'repo-stack' },
    profiles.length ? card({ title: 'Parameter profiles', subtitle: 'Read every parameter and save overlays for trials in the Controller page.',
      body: table({ columns: [{ key: 'name', label: 'Profile', render: (name, row) => h('a', { class: 'table-link', href: `#/params?profile=${encodeURIComponent(row.id)}` }, name) },
        { key: 'path', label: 'File', render: (path) => pathLink(path) }, { key: 'count', label: 'Parameters', numeric: true }], rows: profiles, ...plain }) }) : null,
    picker ? card({ title: 'Configuration files', body: picker }) : null,
    viewer ? card({ title: selected, body: viewer.el }) : null);
}

function scriptTable(scripts) {
  return table({
    columns: [{ key: 'path', label: 'Script', render: (path) => pathLink(path) }, { key: 'language', label: 'Language', render: (value) => value ?? '' },
      { key: 'executable', label: 'Run', sortable: false, render: (value) => (value ? badge('executable', 'ok') : '') }, { key: 'summary', label: 'What it does' }],
    rows: scripts, ...plain,
  });
}

// Long messages start collapsed so the page stays scannable; the Meaning column appears only when a message documents its fields.
function messageSection(message) {
  const documented = message.fields.some((field) => field.comment);
  const columns = [{ key: 'type', label: 'Type', render: (value) => h('code', null, value) }, { key: 'name', label: 'Field', render: (value) => h('strong', null, value) },
    ...(documented ? [{ key: 'comment', label: 'Meaning' }] : [])];
  return h('details', { class: 'repo-message', open: message.fields.length <= 14 },
    h('summary', null, h('a', { href: fileHref(message.path) }, message.name), h('span', { class: 'secondary' }, `${message.fields.length} ${message.fields.length === 1 ? 'field' : 'fields'}`)),
    message.header_comment ? h('p', { class: 'secondary' }, message.header_comment) : null,
    table({ columns, rows: message.fields, ...plain }),
    message.constants.length ? h('p', { class: 'secondary' }, 'Constants: ', message.constants.map((item) => h('code', null, `${item.name} = ${item.value} `))) : null);
}

const SECTIONS = {
  messages: (items) => card({ title: 'Messages', body: h('div', { class: 'repo-messages' }, items.map((message) => messageSection(message))) }),
  launch: (items) => card({ title: 'Launch files', subtitle: 'Nodes and arguments, read from the launch scripts without running them.', body: h('div', { class: 'repo-launch' },
    items.map((file) => h('section', null, h('h3', null, pathLink(file.path)),
      file.nodes.length ? table({ columns: [{ key: 'package', label: 'Package' }, { key: 'executable', label: 'Executable', render: (value) => h('code', null, value ?? '') },
        { key: 'name', label: 'Node name', render: (value) => value ?? '' }], rows: file.nodes, ...plain }) : null,
      file.arguments.length ? table({ columns: [{ key: 'name', label: 'Argument' }, { key: 'default', label: 'Default', render: (value) => h('code', null, value ?? '') },
        { key: 'description', label: 'Meaning' }], rows: file.arguments, ...plain }) : null))) }),
  console_scripts: (items) => card({ title: 'Console scripts', body: table({ columns: [{ key: 'name', label: 'Command', render: (value) => h('code', null, value) },
    { key: 'target', label: 'Entry', render: (value) => h('code', null, value) }], rows: items, ...plain }) }),
  targets: (items) => card({ title: 'Build targets', subtitle: 'From CMakeLists.txt.', body: table({ columns: [
    { key: 'kind', label: 'Kind', render: (value) => badge(value) }, { key: 'name', label: 'Target', render: (value) => h('code', null, value) },
    { key: 'line', label: 'Defined at', numeric: true, render: (line, row) => h('a', { class: 'table-link mono', href: fileHref(row.path, line) }, `${row.path.split('/').pop()}:${line}`) }],
  rows: items, ...plain }) }),
  util: (items) => card({ title: 'Utilities', body: scriptTable(items) }),
  modules: (items) => card({ title: 'Modules', body: table({ columns: [{ key: 'name', label: 'Module', render: (name, row) => h('a', { class: 'table-link mono', href: fileHref(row.path) }, name) },
    { key: 'lines', label: 'Lines', numeric: true, render: (value) => formatNumber(value) }, { key: 'summary', label: 'What it does' }], rows: items, sort: { key: 'name', direction: 'asc' } }) }),
  policies: (items) => card({ title: 'Policy files', body: h('ul', { class: 'repo-list' }, items.map((path) => h('li', null, pathLink(path)))) }),
  groups: (items) => h('div', { class: 'repo-stack' }, items.map((group) => card({ title: group.folder === '.' ? 'tools/' : `tools/${group.folder}/`, body: scriptTable(group.scripts) }))),
  dockerfiles: (items) => card({ title: 'Dockerfiles', body: h('div', { class: 'repo-stack' }, items.map((file) => h('section', null, h('h3', null, pathLink(file.path)),
    h('ol', { class: 'repo-stages' }, file.stages.map((stage) => h('li', null, h('code', null, stage.base), stage.name ? [' as ', badge(stage.name)] : null)))))) }),
  scripts: (items) => card({ title: 'Entry scripts', body: scriptTable(items) }),
  index: (items) => card({ title: 'Document index', body: h('ul', { class: 'repo-list' }, items.map((doc) => h('li', null,
    h('a', { href: `#/docs?path=${encodeURIComponent(doc.path)}` }, doc.title), h('span', { class: 'mono secondary' }, ` ${doc.path}`)))) }),
  routes: (items) => card({ title: `API routes (${items.length})`, body: table({ columns: [{ key: 'method', label: 'Method', render: (value) => badge(value, value === 'GET' ? 'info' : 'warn') },
    { key: 'path', label: 'Path', render: (value) => h('code', null, value) }, { key: 'summary', label: 'Summary' }], rows: items, sort: { key: 'path', direction: 'asc' } }) }),
};

function interfaces(detail) {
  return h('div', { class: 'repo-stack' }, interfaceSections(detail.interfaces).map((key) => SECTIONS[key](detail.interfaces[key])));
}

function tests(detail, suites) {
  const mine = suites.filter((suite) => suite.component === detail.id);
  return h('div', { class: 'repo-stack' },
    card({ title: 'Run the tests', body: h('div', { class: 'repo-test-run' }, detail.tests.command
      ? [h('code', null, detail.tests.command), copyButton('Copy command', detail.tests.command)] : h('p', { class: 'secondary' }, 'No runner is configured for this component.'),
    mine.length ? h('div', { class: 'repo-chips' }, mine.map((suite) => h('a', { class: 'repo-chip-link', href: `#/tests?suite=${encodeURIComponent(suite.id)}` }, icon('play', 15), `Open ${suite.label}`))) : null) }),
    card({ title: `Test files (${detail.test_files.length})`, body: detail.test_files.length ? table({ columns: [{ key: 'path', label: 'File', render: (path) => pathLink(path) },
      { key: 'size', label: 'Size', numeric: true, render: (size) => formatSize(size) }], rows: detail.test_files, ...plain }) : h('p', { class: 'secondary' }, 'No test files were found.') }));
}

function docs(detail) {
  return card({ title: 'Related documents', subtitle: 'Documents that mention this component.', body: h('ul', { class: 'repo-list' }, detail.docs.map((doc) =>
    h('li', null, h('a', { href: `#/docs?path=${encodeURIComponent(doc.path)}` }, doc.title), h('span', { class: 'mono secondary' }, ` ${doc.path}`)))) });
}

export default function component({ params, query, signal, setTitle, navigate }) {
  setTitle('Repository');
  const outlet = h('div', { class: 'repo-panel' }, skeleton({ lines: 6 }));
  const header = h('header', { class: 'repo-head' });
  const strip = h('div', { class: 'repo-tabs' });

  async function load() {
    try {
      const [detail, listing, suites] = await Promise.all([api.get(`/api/repo/component/${encodeURIComponent(params.id)}`, { signal }),
        api.get('/api/repo/components', { signal }), api.get('/api/tests/suites', { signal }).catch(() => ({ suites: [] }))]);
      if (signal.aborted) return;
      setTitle(detail.name);
      const active = resolveTab(detail, params.tab ?? 'overview');
      const languages = Object.entries(detail.stats.lines_by_language).sort((a, b) => b[1] - a[1]);
      header.replaceChildren(h('a', { class: 'repo-back', href: '#/repo' }, icon('arrow', 15), 'Repository'),
        h('div', { class: 'repo-title' }, h('span', { class: 'component-icon' }, icon(componentIcons[detail.id] ?? 'box')),
          h('div', null, h('h1', null, detail.name), h('p', { class: 'secondary' }, detail.summary))),
        h('div', { class: 'repo-head-meta' }, detail.stack.map((item) => badge(item)), languageBar(languages)));
      strip.replaceChildren(tabs({ items: applicableTabs(detail), active, onChange: (id) => { if (id !== active) navigate(`/repo/${detail.id}/${id}`); } }));
      const panels = { overview: () => overview(detail, listing.components), files: () => files(detail, query, signal, navigate), config: () => config(detail, query, signal),
        interfaces: () => interfaces(detail), tests: () => tests(detail, suites.suites), docs: () => docs(detail) };
      outlet.replaceChildren(panels[active]());
    } catch (error) {
      if (signal.aborted) return;
      setTitle('Component unavailable');
      outlet.replaceChildren(empty({ icon: 'warning', title: error.status === 404 ? 'Unknown component' : 'Component unavailable', text: error.message,
        action: h('a', { class: 'button button-primary', href: '#/repo' }, 'Back to the repository') }));
    }
  }
  trackReady(signal, load());
  return h('div', { class: 'repo-page' }, header, strip, outlet);
}
