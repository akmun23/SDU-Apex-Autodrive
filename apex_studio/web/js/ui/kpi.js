import { h } from '../core/dom.js';

export function kpi({ label, value, unit, hint, delta, tone = 'neutral' }) {
  return h('article', { class: 'kpi surface', dataset: { tone } },
    h('div', { class: 'kpi-label' }, label),
    h('div', { class: 'kpi-reading', title: typeof value === 'string' ? value : null },
      h('span', { class: 'kpi-value' }, value), unit ? h('span', { class: 'kpi-unit' }, unit) : null),
    hint || delta ? h('div', { class: 'kpi-foot' }, hint, delta ? h('span', { class: 'kpi-delta' }, delta) : null) : null);
}
