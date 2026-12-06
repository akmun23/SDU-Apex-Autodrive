import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { formatNumber } from '../core/format.js';
import { trackReady } from '../core/store.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { empty } from '../ui/empty.js';
import { textInput } from '../ui/form.js';
import { skeleton } from '../ui/skeleton.js';
import { facets, groupResults, matchParts, snippet } from './search-model.js';
import { fileHref } from './repo-model.js';

const LIMIT = 200;

function chips(label, options, active, onPick) {
  return h('div', { class: 'search-chips', role: 'group', 'aria-label': label },
    h('span', { class: 'label' }, label),
    options.map(({ value, count }) => h('button', { type: 'button', class: 'filter-pill', 'aria-pressed': String(value === active),
      onclick: () => onPick(value === active ? '' : value) }, `${value} `, h('span', { class: 'secondary' }, count))));
}

function fileResult(term, { path, lines }) {
  return h('section', { class: 'search-file' },
    h('header', null, icon('code', 15), h('a', { class: 'mono', href: fileHref(path, lines[0].line) }, path), badge(`${lines.length}`)),
    h('ol', null, lines.map(({ line, text }) => h('li', null,
      h('a', { class: 'search-line mono secondary', href: fileHref(path, line) }, line),
      h('code', null, matchParts(snippet(text, term), term).map(({ text: part, hit }) => (hit ? h('mark', null, part) : part)))))));
}

export default function search({ query, signal, setTitle, navigate }) {
  const term = (query.get('q') ?? '').trim();
  setTitle(term ? `Search: ${term}` : 'Search');
  const state = { area: query.get('area') ?? '', kind: query.get('kind') ?? '', results: [], truncated: false };
  const body = h('div', { class: 'search-body' });
  const input = textInput({ type: 'search', value: term, placeholder: 'Search every text file in the repository', 'aria-label': 'Search the repository', autofocus: true });
  const form = h('form', { class: 'search-form', role: 'search', onsubmit: (event) => {
    event.preventDefault();
    const next = input.value.trim();
    if (next) navigate(`/search?q=${encodeURIComponent(next)}`);
  } }, icon('search', 16), input, button({ label: 'Search', variant: 'primary' }));
  form.lastElementChild.type = 'submit';

  function render() {
    const { areas, kinds } = facets(state.results);
    const groups = groupResults(state.results, state);
    const shown = groups.reduce((sum, { lines }) => sum + lines.length, 0);
    const pick = (key) => (value) => {
      state[key] = value;
      const params = new URLSearchParams({ q: term, ...(state.area && { area: state.area }), ...(state.kind && { kind: state.kind }) });
      history.replaceState(null, '', `#/search?${params}`);
      render();
    };
    body.replaceChildren(
      h('p', { class: 'secondary', role: 'status' }, `${formatNumber(shown)} ${shown === 1 ? 'match' : 'matches'} in ${formatNumber(groups.length)} ${groups.length === 1 ? 'file' : 'files'}`
        + (state.truncated ? ` · showing the first ${LIMIT}; refine the search for more` : '')),
      areas.length > 1 ? chips('Folder', areas, state.area, pick('area')) : null,
      kinds.length > 1 ? chips('Type', kinds, state.kind, pick('kind')) : null,
      groups.length ? h('div', { class: 'search-results' }, groups.map((group) => fileResult(term, group)))
        : empty({ icon: 'search', title: 'No matches', text: 'Nothing in the selected folders and types contains this text.' }));
  }

  async function load() {
    if (!term) {
      body.replaceChildren(empty({ icon: 'search', title: 'Search the repository', text: 'Matches are case-insensitive and cover every text file Studio can read.' }));
      return;
    }
    body.replaceChildren(skeleton({ lines: 6 }));
    try {
      const found = await api.get(`/api/repo/search?q=${encodeURIComponent(term)}&limit=${LIMIT}`, { signal });
      state.results = found.results;
      state.truncated = found.truncated;
      if (!signal.aborted) render();
    } catch (error) {
      if (!signal.aborted) body.replaceChildren(empty({ icon: 'warning', title: 'Search unavailable', text: error.message }));
    }
  }
  trackReady(signal, load());

  return h('div', { class: 'search-page' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Search'),
      h('p', { class: 'secondary' }, 'Find any text in the repository, then open the file at that line.')),
    form, card({ body }));
}
