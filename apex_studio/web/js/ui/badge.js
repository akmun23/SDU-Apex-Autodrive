import { h } from '../core/dom.js';

export function badge(text, tone = 'neutral') {
  return h('span', { class: 'badge', dataset: { tone } }, text);
}
