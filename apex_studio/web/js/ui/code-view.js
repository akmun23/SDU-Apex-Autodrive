import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { markMatches, matchLines, tokenize } from '../core/highlight.js';

const CHUNK = 1500;

function lineNode(number, tokens, selected, query, hit) {
  const parts = markMatches(tokens, query).map(([kind, text, marked]) => {
    return h(marked ? 'mark' : 'span', kind === 'plain' ? null : { class: `tok-${kind}` }, text);
  });
  return h('div', { class: 'code-line', id: `L${number}`, dataset: { line: number, selected: selected ? 'true' : null, hit: hit ? 'true' : null } },
    h('a', { class: 'code-no', href: `#L${number}`, 'aria-label': `Line ${number}`, dataset: { line: number } }, String(number)),
    h('span', { class: 'code-text' }, parts.length ? parts : '\n'));
}

// Highlighted, line-numbered source with in-file find (`/`), wrap toggle and line selection.
export function codeView({ text, language, range = null, onSelect, compact = false }) {
  const tokens = tokenize(text, language);
  const plain = tokens.map((line) => line.map(([, part]) => part).join(''));
  const state = { query: '', matches: [], current: -1, shown: 0, range, wrap: false };
  const body = h('div', { class: 'code-lines', role: 'region', 'aria-label': 'Source', tabindex: 0 });
  const more = h('div', { class: 'code-more' });
  const count = h('span', { class: 'code-count secondary', 'aria-live': 'polite' });
  const find = h('input', { class: 'input code-find', type: 'search', placeholder: 'Find in file  /', 'aria-label': 'Find in file',
    oninput: () => search(find.value), onkeydown: (event) => {
      if (event.key === 'Enter') { event.preventDefault(); step(event.shiftKey ? -1 : 1); }
      if (event.key === 'Escape') { find.value = ''; search(''); body.focus(); }
    } });
  const wrap = h('button', { class: 'button button-ghost button-small', type: 'button', 'aria-pressed': 'false',
    onclick: () => { state.wrap = !state.wrap; wrap.setAttribute('aria-pressed', String(state.wrap)); root.classList.toggle('code-wrap', state.wrap); } },
  'Wrap lines');
  const root = h('div', { class: `code ${compact ? 'code-compact' : ''}` },
    h('div', { class: 'code-toolbar' }, h('label', { class: 'code-search' }, icon('search', 15), find), count,
      h('button', { class: 'button button-ghost button-small', type: 'button', 'aria-label': 'Previous match', onclick: () => step(-1) }, '↑'),
      h('button', { class: 'button button-ghost button-small', type: 'button', 'aria-label': 'Next match', onclick: () => step(1) }, '↓'), wrap),
    body, more);

  const selected = (number) => state.range && number >= state.range.start && number <= state.range.end;

  function render(upTo) {
    const end = Math.min(tokens.length, Math.max(upTo, Math.min(tokens.length, CHUNK)));
    const hits = new Set(state.matches);
    body.replaceChildren(...Array.from({ length: end }, (_, index) => lineNode(index + 1, tokens[index], selected(index + 1), state.query, hits.has(index))));
    state.shown = end;
    more.replaceChildren(end < tokens.length ? h('button', { class: 'button button-small', type: 'button',
      onclick: () => render(Math.min(tokens.length, end + CHUNK)) }, `Show ${Math.min(CHUNK, tokens.length - end)} more lines (${end} of ${tokens.length})`) : '');
    if (state.current >= 0) mark();
  }

  // Scrolls only the code pane, never the page.
  function center(line) {
    body.scrollTop += line.getBoundingClientRect().top - body.getBoundingClientRect().top - body.clientHeight / 2;
  }

  function mark() {
    body.querySelector('.code-line[data-current]')?.removeAttribute('data-current');
    const target = body.querySelector(`#L${state.matches[state.current] + 1}`);
    if (target) {
      target.dataset.current = 'true';
      center(target);
    }
  }

  function search(query) {
    state.query = query;
    state.matches = matchLines(plain, query);
    state.current = state.matches.length ? 0 : -1;
    const last = state.matches.at(-1) ?? 0;
    render(Math.max(state.shown, Math.min(tokens.length, last + 1)));
    count.textContent = query ? (state.matches.length ? `${state.current + 1} / ${state.matches.length}` : 'No matches') : '';
  }

  function step(direction) {
    if (!state.matches.length) return;
    state.current = (state.current + direction + state.matches.length) % state.matches.length;
    if (state.matches[state.current] >= state.shown) render(state.matches[state.current] + 1);
    else mark();
    count.textContent = `${state.current + 1} / ${state.matches.length}`;
  }

  body.addEventListener('click', (event) => {
    const link = event.target.closest('.code-no');
    if (!link) return;
    event.preventDefault();
    const line = Number(link.dataset.line);
    const start = event.shiftKey && state.range ? Math.min(state.range.start, line) : line;
    const end = event.shiftKey && state.range ? Math.max(state.range.end, line) : line;
    state.range = { start, end };
    body.querySelectorAll('.code-line').forEach((node) => {
      const number = Number(node.dataset.line);
      if (selected(number)) node.dataset.selected = 'true';
      else node.removeAttribute('data-selected');
    });
    onSelect?.(state.range);
  });
  root.addEventListener('keydown', (event) => {
    if (event.key === '/' && !event.ctrlKey && !event.metaKey && event.target.tagName !== 'INPUT') {
      event.preventDefault();
      find.focus();
      find.select();
    }
  });

  render(Math.max(CHUNK, (state.range?.end ?? 0) + 40));
  return {
    el: root,
    reveal() {
      const line = state.range && body.querySelector(`#L${state.range.start}`);
      if (line) center(line);
    },
    focusFind() { find.focus(); },
  };
}
