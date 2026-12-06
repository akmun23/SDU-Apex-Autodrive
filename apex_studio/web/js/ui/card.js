import { h } from '../core/dom.js';

export function card({ title, subtitle, actions, body }) {
  return h('section', { class: 'card' },
    title || subtitle || actions ? h('header', { class: 'card-header' },
      h('div', null, title ? h('h2', { class: 'section-title' }, title) : null,
        subtitle ? h('p', { class: 'secondary' }, subtitle) : null), actions) : null,
    body);
}
