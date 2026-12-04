import { h } from './dom.js';
import { button } from '../ui/button.js';
import { statusdot } from '../ui/statusdot.js';

export function toast(message, tone = 'ok') {
  let region = document.querySelector('.toast-region');
  if (!region) {
    region = h('div', { class: 'toast-region', 'aria-live': 'polite', 'aria-relevant': 'additions' });
    document.body.append(region);
  }
  const remove = () => {
    clearTimeout(timer);
    item.remove();
  };
  const item = h('div', { class: 'toast', dataset: { tone } }, statusdot(tone),
    h('span', null, message), button({ label: 'Dismiss notification', icon: 'close', size: 'icon',
      variant: 'ghost', onclick: remove }));
  const timer = setTimeout(remove, 5500);
  item.addEventListener('focusin', () => clearTimeout(timer));
  region.append(item);
  return item;
}
