import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { textInput } from './form.js';
import { modal } from './modal.js';

function fuzzyScore(text, query) {
  const label = text.toLowerCase();
  if (label.startsWith(query)) return 0;
  let cursor = 0;
  let last = -1;
  for (const letter of query) {
    last = label.indexOf(letter, cursor);
    if (last < 0) return Infinity;
    cursor = last + 1;
  }
  return last + 1 - query.length + 1;
}

export function matchPalette(items, query) {
  const term = query.trim().toLowerCase();
  return items.map((item) => ({ item, score: fuzzyScore(item.label, term) }))
    .filter(({ score }) => Number.isFinite(score)).sort((a, b) => a.score - b.score)
    .map(({ item }) => item);
}

export function palette({ items, navigate }) {
  let result = [], current = 0;
  const input = textInput({
    role: 'combobox', 'aria-label': 'Search pages', 'aria-controls': 'palette-results',
    'aria-expanded': true, 'aria-autocomplete': 'list', placeholder: 'Search pages…',
    autofocus: true, oninput: () => { current = 0; render(); },
    onkeydown: (event) => {
      if (['ArrowDown', 'ArrowUp'].includes(event.key) && result.length) {
        event.preventDefault();
        current = (current + (event.key === 'ArrowDown' ? 1 : result.length - 1)) % result.length;
        render();
        options.children[current]?.scrollIntoView({ block: 'nearest' });
      } else if (event.key === 'Enter' && result[current]) {
        event.preventDefault();
        choose(result[current]);
      }
    },
  });
  const options = h('div', { id: 'palette-results', role: 'listbox', 'aria-label': 'Pages' });
  const feedback = h('p', { class: 'palette-empty secondary', role: 'status', hidden: true }, 'No matching pages.');
  const element = modal({ title: 'Go to page', body: [input, options, feedback] });
  element.classList.add('palette');

  function choose(item) {
    element.close();
    navigate(item.path);
  }

  function render() {
    result = matchPalette(items, input.value);
    options.replaceChildren(...result.map((item, index) => h('div', {
      role: 'option', class: 'palette-option', id: `palette-option-${index}`,
      'aria-selected': index === current, onclick: () => choose(item),
      onmousedown: (event) => event.preventDefault(),
    }, icon(item.icon), h('span', null, item.label), icon('arrow', 15))));
    if (result.length) input.setAttribute('aria-activedescendant', `palette-option-${current}`);
    else input.removeAttribute('aria-activedescendant');
    feedback.hidden = result.length > 0;
  }

  return {
    el: element,
    open() {
      if (element.open) return;
      input.value = '';
      current = 0;
      render();
      element.showModal();
      input.focus();
    },
  };
}
