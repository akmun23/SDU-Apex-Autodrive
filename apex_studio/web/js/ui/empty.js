import { h } from '../core/dom.js';
import { icon as glyph } from '../core/icons.js';

export function empty({ icon, title, text, action }) {
  return h('div', { class: 'empty' },
    icon ? h('div', { class: 'empty-icon' }, typeof icon === 'string' ? glyph(icon, 21) : icon) : null,
    h('h3', null, title), text ? h('p', null, text) : null, action);
}
