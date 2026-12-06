import { h } from '../core/dom.js';

export function tabs({ items, active, onChange }) {
  const selected = Math.max(0, items.findIndex((item) => item.id === active));
  const buttons = [];
  function select(index, focus = false) {
    buttons.forEach((element, position) => {
      element.tabIndex = position === index ? 0 : -1;
      element.setAttribute('aria-selected', String(position === index));
    });
    if (focus) buttons[index].focus();
    onChange(items[index].id);
  }
  for (const [index, item] of items.entries()) {
    buttons.push(h('button', {
      type: 'button', role: 'tab', dataset: { tab: item.id }, tabindex: index === selected ? 0 : -1,
      'aria-selected': index === selected, 'aria-controls': item.controls,
      onclick: () => select(index),
      onkeydown: (event) => {
        const positions = { ArrowRight: (index + 1) % items.length, ArrowLeft: (index - 1 + items.length) % items.length,
          Home: 0, End: items.length - 1 };
        if (!Object.hasOwn(positions, event.key)) return;
        event.preventDefault();
        select(positions[event.key], true);
      },
    }, item.label));
  }
  return h('div', { class: 'tabs', role: 'tablist' }, buttons);
}
