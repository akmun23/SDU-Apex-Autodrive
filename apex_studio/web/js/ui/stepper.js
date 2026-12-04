import { h } from '../core/dom.js';

export function stepper({ items, active, onChange }) {
  const current = items.findIndex(({ id }) => id === active);
  return h('ol', { class: 'stepper', 'aria-label': 'Steps' }, items.map(({ id, label, disabled }, index) => {
    const props = { class: 'step', 'aria-current': index === current ? 'step' : null };
    const position = h('span', { class: 'step-number' }, index + 1);
    return h('li', null, onChange ? h('button', { ...props, type: 'button', disabled,
      onclick: () => onChange(id) }, position, label) : h('span', props, position, label));
  }));
}
