import { h } from '../core/dom.js';
import { icon as glyph } from '../core/icons.js';

export function badge(text, tone = 'neutral') {
  return h('span', { class: 'badge', dataset: { tone } }, text);
}

export function statusdot(status) {
  return h('span', { class: 'statusdot', dataset: { status }, 'aria-hidden': 'true' });
}

export function button({ label, icon, variant = 'secondary', size = '', onclick, disabled, loading }) {
  return h('button', {
    class: `button button-${variant} ${size ? `button-${size}` : ''}`.trim(),
    type: 'button', onclick, disabled: Boolean(disabled || loading), 'aria-busy': loading ? 'true' : null,
    'aria-label': size === 'icon' ? label : null, title: size === 'icon' ? label : null,
  }, typeof icon === 'string' ? glyph(icon, 16) : icon, size === 'icon' ? null : h('span', null, label));
}

export function card({ title, subtitle, actions, body }) {
  return h('section', { class: 'card' },
    title || subtitle || actions ? h('header', { class: 'card-header' },
      h('div', null, title ? h('h2', { class: 'section-title' }, title) : null,
        subtitle ? h('p', { class: 'secondary' }, subtitle) : null), actions) : null,
    body);
}

const spoken = { ok: 'Ready', warn: 'Check required', fail: 'Failed' };

export function checklist(checks) {
  return h('ul', { class: 'readiness-list' }, checks.map(({ label, status, detail, hint }) =>
    h('li', null, h('div', { class: 'check-heading' }, statusdot(status), h('span', null, label),
      h('span', { class: 'sr-only' }, spoken[status])),
    h('div', { class: 'check-notes' }, h('span', { class: 'check-detail', title: detail }, detail),
      hint ? h('span', { class: 'check-hint', title: hint }, hint) : null))));
}

export function empty({ icon, title, text, action }) {
  return h('div', { class: 'empty' },
    icon ? h('div', { class: 'empty-icon' }, typeof icon === 'string' ? glyph(icon, 21) : icon) : null,
    h('h3', null, title), text ? h('p', null, text) : null, action);
}

export function kpi({ label, value, unit, hint, delta, tone = 'neutral' }) {
  return h('article', { class: 'kpi surface', dataset: { tone } },
    h('div', { class: 'kpi-label' }, label),
    h('div', { class: 'kpi-reading', title: typeof value === 'string' ? value : null },
      h('span', { class: 'kpi-value' }, value), unit ? h('span', { class: 'kpi-unit' }, unit) : null),
    hint || delta ? h('div', { class: 'kpi-foot' }, hint, delta ? h('span', { class: 'kpi-delta' }, delta) : null) : null);
}

export function skeleton({ lines = 3, label = 'Loading' } = {}) {
  return h('div', { class: 'skeleton', role: 'status' },
    h('span', { class: 'sr-only' }, label),
    Array.from({ length: lines }, () => h('span', { class: 'skeleton-line', 'aria-hidden': 'true' })));
}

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

export function drawer(options) {
  const element = modal(options);
  element.classList.add('drawer');
  return element;
}
