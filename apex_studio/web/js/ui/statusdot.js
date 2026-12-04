import { h } from '../core/dom.js';

export function statusdot(status) {
  return h('span', { class: 'statusdot', dataset: { status }, 'aria-hidden': 'true' });
}
