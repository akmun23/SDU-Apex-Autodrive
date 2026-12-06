import { h } from '../core/dom.js';
import { statusdot } from './statusdot.js';

const spoken = { ok: 'Ready', warn: 'Check required', fail: 'Failed' };

export function checklist(checks) {
  return h('ul', { class: 'readiness-list' }, checks.map(({ label, status, detail, hint }) =>
    h('li', null, h('div', { class: 'check-heading' }, statusdot(status), h('span', null, label),
      h('span', { class: 'sr-only' }, spoken[status])),
    h('div', { class: 'check-notes' }, h('span', { class: 'check-detail', title: detail }, detail),
      hint ? h('span', { class: 'check-hint', title: hint }, hint) : null))));
}
