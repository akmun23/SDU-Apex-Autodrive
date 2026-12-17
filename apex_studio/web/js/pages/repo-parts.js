import { h } from '../core/dom.js';
import { formatNumber } from '../core/format.js';
import { icon } from '../core/icons.js';
import { badge } from '../ui/primitives.js';

export const componentGroups = { ros: 'ROS 2 packages', offline: 'Offline tools', data: 'Data & docs' };
export const componentIcons = {
  mpc: 'activity', localization: 'route', planning: 'map', control: 'sliders', bridge: 'link',
  msgs: 'layers', optimizer: 'route', studio: 'overview', simulation: 'play', analysis: 'activity', tests: 'check',
  docs: 'book', docker: 'docker',
  third_party: 'box',
};
export const languageColors = { 'C++': 1, Python: 2, JavaScript: 3, 'C#': 4, YAML: 5, CUDA: 6, Markdown: 7 };

export const languageColor = (name) => `var(--s${languageColors[name] ?? 8})`;

export function languageBar(entries) {
  const total = entries.reduce((sum, [, count]) => sum + count, 0);
  const legend = entries.map(([name, count]) => `${name} ${formatNumber(count)} lines`).join(' · ');
  return h('div', { class: 'language-bar', role: total ? 'img' : null, 'aria-label': legend || null, title: legend || null },
    entries.map(([name, count]) => h('span', { style: { flexGrow: count, background: languageColor(name) } })));
}

export function componentCard(component) {
  const { id, name, summary, stack, stats, tests } = component;
  const types = Object.entries(stats.lines_by_language).sort((a, b) => b[1] - a[1]);
  const total = types.reduce((sum, [, count]) => sum + count, 0);
  return h('a', { class: 'component surface', href: `#/repo/${encodeURIComponent(id)}` },
    h('div', { class: 'component-head' }, h('span', { class: 'component-icon' }, icon(componentIcons[id] ?? 'box')),
      h('h4', null, name), icon('diagonal', 15)),
    h('p', { class: 'secondary' }, summary),
    h('div', { class: 'component-stack' }, stack.map((text) => badge(text))),
    h('div', { class: 'component-metrics' },
      h('span', null, `${formatNumber(stats.files)} files`), h('span', null, `${formatNumber(total)} lines`),
      h('span', null, tests.files ? `${formatNumber(tests.files)} tests` : 'no tests')),
    languageBar(types));
}
