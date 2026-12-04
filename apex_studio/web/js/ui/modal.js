import { h } from '../core/dom.js';
import { button } from './button.js';

let dialogId = 0;

export function modal({ title, body, actions, onClose }) {
  const heading = `dialog-title-${++dialogId}`;
  const dialog = h('dialog', { class: 'dialog', 'aria-labelledby': heading, onClose },
    h('div', { class: 'dialog-header' }, h('h2', { id: heading }, title),
      button({ label: 'Close', icon: 'close', variant: 'ghost', size: 'icon', onclick: () => dialog.close() })),
    h('div', { class: 'dialog-body' }, body),
    actions ? h('footer', { class: 'dialog-actions' }, actions) : null);
  return dialog;
}
