import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { componentIcons } from '../pages/repo/parts.js';
import { fileHref } from '../pages/repo/model.js';
import { textInput } from './form.js';
import { modal } from './primitives.js';
import { arrange, flatten, parseQuery, pushRecent } from './palette-model.js';

export { matchPalette } from './palette-model.js';

const RECENTS_KEY = 'apex-recents';
const SOURCE_AGE = 30_000;
const FILE_DELAY = 150;

function storedRecents() {
  try {
    const stored = JSON.parse(localStorage.getItem(RECENTS_KEY) ?? '[]');
    return Array.isArray(stored) ? stored.filter((item) => typeof item?.path === 'string' && typeof item.label === 'string') : [];
  } catch {
    return [];
  }
}

function saveRecents(recents) {
  try {
    localStorage.setItem(RECENTS_KEY, JSON.stringify(recents));
  } catch {
    // The browser can restrict local storage.
  }
}

// Components, documents, parameter profiles and runs; a source that fails to load is left out.
async function loadSources() {
  const [components, docs, profiles, runs] = await Promise.allSettled(
    ['/api/repo/components', '/api/repo/docs', '/api/params', '/api/runs'].map((path) => api.get(path)));
  const read = (result, pick) => (result.status === 'fulfilled' ? pick(result.value) : []);
  return [
    ...read(components, ({ components: list }) => list.map((item) => ({ kind: 'component', label: item.name, detail: item.path,
      path: `/repo/${item.id}`, icon: componentIcons[item.id] ?? 'box' }))),
    ...read(docs, ({ docs: list }) => list.map((item) => ({ kind: 'doc', label: item.title, detail: item.path,
      path: `/docs?path=${encodeURIComponent(item.path)}`, icon: 'book' }))),
    ...read(profiles, ({ profiles: list }) => list.map((item) => ({ kind: 'profile', label: item.name, detail: item.path,
      path: `/params?profile=${encodeURIComponent(item.id)}`, icon: 'sliders' }))),
    ...read(runs, ({ runs: list }) => list.slice(0, 40).map((item) => ({ kind: 'run', label: item.id,
      detail: [item.track, item.state].filter(Boolean).join(' · '), path: `/runs/${encodeURIComponent(item.id)}`, icon: 'activity' }))),
  ];
}

const HINTS = [['↑↓', 'move'], ['↵', 'open'], ['>', 'pages'], ['/', 'files'], ['#', 'runs']];

export function palette({ items, navigate }) {
  const pages = items.map((item) => ({ ...item, kind: 'page' }));
  let sources = [], loadedAt = 0, recents = storedRecents(), files = [], sections = [], flat = [], current = 0;
  let fileTimer, fileRequest = 0, lastQuery = '';

  const input = textInput({
    role: 'combobox', 'aria-label': 'Search Studio', 'aria-controls': 'palette-results',
    'aria-expanded': true, 'aria-autocomplete': 'list', placeholder: 'Search pages, files, runs…  (> pages  / files  # runs)',
    autofocus: true, oninput: () => { current = 0; render(); searchFiles(); },
    onkeydown: (event) => {
      if (['ArrowDown', 'ArrowUp'].includes(event.key) && flat.length) {
        event.preventDefault();
        current = (current + (event.key === 'ArrowDown' ? 1 : flat.length - 1)) % flat.length;
        render();
        options.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
      } else if (event.key === 'Enter' && flat[current]) {
        event.preventDefault();
        choose(flat[current]);
      }
    },
  });
  const options = h('div', { id: 'palette-results', role: 'listbox', 'aria-label': 'Results' });
  const feedback = h('p', { class: 'palette-empty secondary', role: 'status', hidden: true });
  const hints = h('footer', { class: 'palette-hints secondary', 'aria-hidden': 'true' },
    HINTS.map(([key, text]) => h('span', null, h('kbd', null, key), ` ${text}`)));
  const element = modal({ title: 'Search Studio', body: [input, options, feedback, hints] });
  element.classList.add('palette');

  function choose(item) {
    element.close();
    if (item.kind !== 'search') {
      recents = pushRecent(recents, item);
      saveRecents(recents);
    }
    navigate(item.path);
  }

  function render() {
    const raw = input.value;
    const query = raw.trim();
    if (query !== lastQuery) current = 0;
    lastQuery = query;
    sections = arrange({ items: [...pages, ...sources], files, recents, raw });
    flat = flatten(sections);
    let index = 0;
    options.replaceChildren(...sections.flatMap(({ label, items: entries }) => [
      h('div', { class: 'palette-section label', role: 'presentation' }, label),
      ...entries.map((item) => {
        const position = index++;
        return h('div', {
          role: 'option', class: 'palette-option', id: `palette-option-${position}`,
          'aria-selected': position === current, onclick: () => choose(item), onmousedown: (event) => event.preventDefault(),
        }, icon(item.icon ?? 'code'), h('span', { class: 'palette-label' }, item.label),
        item.detail ? h('small', { class: 'palette-detail mono secondary' }, item.detail) : null, icon('arrow', 15));
      }),
    ]));
    if (flat.length) input.setAttribute('aria-activedescendant', `palette-option-${current}`);
    else input.removeAttribute('aria-activedescendant');
    feedback.hidden = flat.length > 0;
    feedback.textContent = parseQuery(raw).mode === 'file' && !parseQuery(raw).term ? 'Type part of a file name.' : 'Nothing matches.';
  }

  function searchFiles() {
    clearTimeout(fileTimer);
    const { mode, term } = parseQuery(input.value);
    if (term.length < 2 || (mode && mode !== 'file')) {
      files = [];
      render();
      return;
    }
    const request = ++fileRequest;
    fileTimer = setTimeout(async () => {
      try {
        const found = await api.get(`/api/repo/files?q=${encodeURIComponent(term)}&limit=${mode ? 12 : 4}`);
        if (request !== fileRequest) return;
        files = found.files.map((path) => ({ kind: 'file', label: path.split('/').pop(), detail: path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '',
          path: fileHref(path).slice(1), icon: 'code' }));
      } catch {
        if (request !== fileRequest) return;
        files = [];
      }
      render();
    }, FILE_DELAY);
  }

  async function refreshSources() {
    if (Date.now() - loadedAt < SOURCE_AGE) return;
    loadedAt = Date.now();
    sources = await loadSources();
    if (element.open) render();
  }

  return {
    el: element,
    open() {
      if (element.open) return;
      input.value = '';
      current = 0;
      files = [];
      recents = storedRecents();
      render();
      element.showModal();
      input.focus();
      refreshSources();
    },
  };
}
