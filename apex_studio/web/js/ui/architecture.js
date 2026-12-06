import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { connections, layoutArchitecture } from '../pages/repo-model.js';

const NS = 'http://www.w3.org/2000/svg';
export const COMPONENT_COLORS = { bridge: 3, localization: 1, planning: 4, mpc: 2, control: 5, msgs: 7 };

function svg(tag, attributes = {}, ...children) {
  const element = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) if (value != null) element.setAttribute(key, String(value));
  element.append(...children.flat().filter((child) => child != null));
  return element;
}

const colorOf = (node) => `var(--s${COMPONENT_COLORS[node.component] ?? 8})`;

function marker(id, fill) {
  return svg('marker', { id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' },
    svg('path', { d: 'M0 1.2 9 5 0 8.8Z', fill }));
}

// Interactive architecture diagram: lanes left to right, nodes as cards, edges as curves with topic labels on hover.
export function architectureDiagram(data, { components = [], navigate }) {
  const layout = layoutArchitecture(data);
  const names = new Map(components.map((item) => [item.id, item.name]));
  const detail = h('div', { class: 'arch-detail surface', 'aria-live': 'polite' });
  const edgeElements = new Map();
  const nodeElements = new Map();
  let pinned = null;

  const edges = layout.edges.map((edge) => {
    const path = svg('path', { class: 'arch-edge', d: edge.path, 'marker-end': 'url(#arch-arrow)' });
    const label = svg('text', { class: 'arch-edge-label', x: edge.anchor.x, y: edge.anchor.y - 6, 'text-anchor': 'middle' }, edge.topic);
    const group = svg('g', { 'data-edge': edge.id }, svg('title', {}, `${edge.topic} — ${edge.label}`), path, label);
    edgeElements.set(edge.id, { group, edge });
    return group;
  });

  const nodes = layout.nodes.map((node) => {
    const accent = colorOf(node);
    const open = () => (node.component ? navigate(`/repo/${node.component}`) : null);
    const group = svg('g', { class: 'arch-node', tabindex: 0, role: node.component ? 'link' : 'img', 'data-node': node.id,
      'aria-label': `${node.label}${node.ros_node ? `, node ${node.ros_node}` : ''}`, transform: `translate(${node.x} ${node.y})`, style: `--accent-node: ${accent}` },
    svg('title', {}, node.summary),
    svg('rect', { class: 'arch-card', width: node.width, height: node.height, rx: 12 }),
    svg('rect', { class: 'arch-bar', x: 0, y: 12, width: 4, height: node.height - 24, rx: 2 }),
    svg('text', { class: 'arch-label', x: 18, y: 32 }, node.label),
    svg('text', { class: 'arch-sub', x: 18, y: 54 }, node.ros_node ?? (node.kind === 'data' ? 'data file' : node.kind === 'sim' ? 'external process' : '')));
    group.addEventListener('mouseenter', () => focus(node.id));
    group.addEventListener('focus', () => focus(node.id));
    group.addEventListener('mouseleave', () => focus(pinned));
    group.addEventListener('blur', () => focus(pinned));
    group.addEventListener('click', () => { pinned = pinned === node.id ? null : node.id; focus(pinned); open(); });
    group.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); }
    });
    nodeElements.set(node.id, { group, node });
    return group;
  });

  function describe(nodeId) {
    if (!nodeId) {
      detail.replaceChildren(h('p', { class: 'secondary' }, 'Point at a node to see its topics. Select it to open its component.'),
        h('ul', { class: 'arch-legend' }, Object.entries(COMPONENT_COLORS).filter(([id]) => layout.nodes.some((node) => node.component === id)).map(([id, color]) =>
          h('li', null, h('span', { class: 'arch-swatch', style: { background: `var(--s${color})` } }), names.get(id) ?? id))));
      return;
    }
    const { node } = nodeElements.get(nodeId);
    const around = connections(layout, nodeId);
    const list = (title, items, side) => h('div', null, h('h4', { class: 'label' }, title),
      items.length ? h('ul', { class: 'arch-topics' }, items.map((edge) => h('li', null, h('code', null, edge.topic),
        h('span', { class: 'secondary' }, ` ${side === 'in' ? 'from' : 'to'} ${nodeElements.get(side === 'in' ? edge.from : edge.to).node.label}`))))
        : h('p', { class: 'secondary' }, 'None'));
    detail.replaceChildren(
      h('div', null, h('h3', null, node.label), h('p', { class: 'secondary' }, node.summary),
        node.component ? h('a', { class: 'button button-small', href: `#/repo/${node.component}` }, `Open ${names.get(node.component) ?? node.component}`, icon('arrow', 15)) : null),
      list('Inputs', around.incoming, 'in'), list('Outputs', around.outgoing, 'out'));
  }

  function focus(nodeId) {
    const around = nodeId ? connections(layout, nodeId) : null;
    for (const { group, edge } of edgeElements.values()) {
      const active = around && (edge.from === nodeId || edge.to === nodeId);
      group.dataset.state = !around ? '' : active ? 'active' : 'dim';
      group.querySelector('path').setAttribute('marker-end', active ? 'url(#arch-arrow-active)' : 'url(#arch-arrow)');
    }
    for (const [id, { group }] of nodeElements) group.dataset.state = !around ? '' : around.related.has(id) ? 'active' : 'dim';
    describe(nodeId);
  }

  const lanes = layout.lanes.map((lane) => svg('g', { class: 'arch-lane' },
    svg('rect', { x: lane.x, y: lane.y, width: lane.width, height: lane.height, rx: 14 }),
    svg('text', { x: lane.x + lane.width / 2, y: 24, 'text-anchor': 'middle' }, lane.label)));

  const diagram = svg('svg', { class: 'arch-svg', viewBox: `0 0 ${layout.width} ${layout.height}`, role: 'group', 'aria-label': 'Architecture diagram' },
    svg('defs', {}, marker('arch-arrow', 'var(--text-3)'), marker('arch-arrow-active', 'var(--accent)')), lanes, edges, nodes);
  diagram.style.minWidth = `${Math.round(layout.width * 0.8)}px`;
  focus(null);
  return h('div', { class: 'arch' }, h('div', { class: 'arch-scroll' }, diagram), detail);
}
