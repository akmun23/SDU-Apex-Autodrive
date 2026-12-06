import { h } from '../core/dom.js';

export function skeleton({ lines = 3, label = 'Loading' } = {}) {
  return h('div', { class: 'skeleton', role: 'status' },
    h('span', { class: 'sr-only' }, label),
    Array.from({ length: lines }, () => h('span', { class: 'skeleton-line', 'aria-hidden': 'true' })));
}
