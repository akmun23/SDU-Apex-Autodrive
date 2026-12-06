import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { ago, formatNumber } from '../core/format.js';
import { icon } from '../core/icons.js';
import { trackReady } from '../core/store.js';
import { architectureDiagram } from '../ui/architecture.js';
import { badge } from '../ui/badge.js';
import { card } from '../ui/card.js';
import { empty } from '../ui/empty.js';
import { kpi } from '../ui/kpi.js';
import { skeleton } from '../ui/skeleton.js';
import { componentCard, componentGroups, languageColor } from './repo-parts.js';
import { fileHref, languageTotals, repositoryTotals, statusLabel } from './repo-model.js';

const unavailable = (title, error) => empty({ icon: 'warning', title, text: error.message });

function statistics(components) {
  const totals = repositoryTotals(components);
  const languages = languageTotals(components);
  const peak = languages[0]?.lines ?? 1;
  return h('div', { class: 'repo-stats' },
    h('div', { class: 'repo-kpis' },
      kpi({ label: 'Components', value: formatNumber(components.length) }), kpi({ label: 'Files', value: formatNumber(totals.files) }),
      kpi({ label: 'Lines', value: formatNumber(totals.lines) }), kpi({ label: 'Test files', value: formatNumber(totals.tests) })),
    h('ul', { class: 'repo-languages', 'aria-label': 'Lines by language' }, languages.slice(0, 10).map(({ language, lines }) =>
      h('li', null, h('span', { class: 'repo-language-name' }, language),
        h('span', { class: 'repo-language-bar' }, h('span', { style: { width: `${(lines / peak) * 100}%`, background: languageColor(language) } })),
        h('span', { class: 'mono secondary' }, formatNumber(lines))))));
}

function gitCard(git) {
  const changes = git.changed.length ? h('ul', { class: 'repo-changes' }, git.changed.map(({ status, path }) =>
    h('li', null, h('span', { class: 'repo-status', title: statusLabel(status) }, status.trim() || '·'), h('a', { class: 'mono', href: fileHref(path) }, path))))
    : h('p', { class: 'secondary' }, 'The working tree is clean.');
  return h('div', { class: 'repo-git' },
    h('div', { class: 'repo-git-head' }, icon('branch', 16), h('strong', { class: 'mono' }, git.branch ?? 'detached HEAD'),
      git.commit ? h('span', { class: 'mono secondary' }, git.commit.slice(0, 7)) : null,
      git.ahead ? badge(`${git.ahead} ahead`, 'info') : null, git.dirty ? badge(`${git.changed.length} changed`, 'warn') : badge('clean', 'ok')),
    changes,
    h('ul', { class: 'repo-commits', 'aria-label': 'Recent commits' }, git.recent.map(({ hash, subject, date }) =>
      h('li', null, h('code', null, hash.slice(0, 7)), h('span', { title: subject }, subject), h('time', { datetime: date }, ago(date))))));
}

function docsIndex(docs) {
  const groups = new Map();
  for (const doc of docs) groups.set(doc.group, [...(groups.get(doc.group) ?? []), doc]);
  return h('div', { class: 'repo-docs' }, [...groups].map(([group, items]) => h('section', null,
    h('h3', { class: 'label' }, group === 'root' ? 'Repository' : group),
    h('ul', null, items.map((doc) => h('li', null, h('a', { href: `#/docs?path=${encodeURIComponent(doc.path)}` }, doc.title),
      h('span', { class: 'mono secondary' }, doc.path)))))));
}

export default function repository({ setTitle, signal, navigate }) {
  setTitle('Repository');
  const slots = Object.fromEntries(['map', 'stats', 'grid', 'git', 'docs'].map((key) => [key, h('div', null, skeleton({ lines: 4 }))]));

  async function load(path, slot, render, title) {
    try {
      const payload = await api.get(path, { signal });
      if (!signal.aborted) slot.replaceChildren(render(payload));
    } catch (error) {
      if (!signal.aborted) slot.replaceChildren(unavailable(title, error));
    }
  }

  const components = api.get('/api/repo/components', { signal });
  const architecture = api.get('/api/repo/architecture', { signal });
  const done = [
    Promise.all([components, architecture]).then(([{ components: list }, data]) => {
      if (!signal.aborted) slots.map.replaceChildren(architectureDiagram(data, { components: list, navigate }));
    }).catch((error) => { if (!signal.aborted) slots.map.replaceChildren(unavailable('Architecture unavailable', error)); }),
    components.then(({ components: list }) => {
      if (signal.aborted) return;
      slots.stats.replaceChildren(statistics(list));
      slots.grid.replaceChildren(...Object.entries(componentGroups).flatMap(([kind, label]) => {
        const group = list.filter((item) => item.kind === kind);
        return group.length ? h('section', { class: 'component-group' }, h('h3', { class: 'label' }, label),
          h('div', { class: 'component-grid' }, group.map(componentCard))) : [];
      }));
    }).catch((error) => { if (!signal.aborted) { slots.stats.replaceChildren(unavailable('Statistics unavailable', error)); slots.grid.replaceChildren(unavailable('Components unavailable', error)); } }),
    load('/api/repo/git', slots.git, gitCard, 'Git status unavailable'),
    load('/api/repo/docs', slots.docs, ({ docs }) => docsIndex(docs), 'Documents unavailable'),
  ];
  trackReady(signal, Promise.allSettled(done));

  return h('div', { class: 'repo-page' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Repository'),
      h('p', { class: 'secondary' }, 'How the parts connect, what each one contains, and every file in it.'),
      h('a', { class: 'button button-small repo-browse', href: '#/repo/file?path=' }, icon('code', 15), 'Browse all files')),
    card({ title: 'Architecture', subtitle: 'Runtime data flow from the simulator to the controller and back.', body: slots.map }),
    card({ title: 'Components', body: h('div', { class: 'component-map' }, slots.grid) }),
    h('div', { class: 'repo-columns' }, card({ title: 'Size', body: slots.stats }), card({ title: 'Git', body: slots.git })),
    card({ title: 'Documents', subtitle: 'Opens in the document reader.', body: slots.docs }));
}
