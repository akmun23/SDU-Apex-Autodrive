import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { dateTime } from '../../core/format.js';
import { lineChart } from '../../charts/chart.js';
import { badge } from '../../ui/badge.js';
import { card } from '../../ui/card.js';
import { logview } from '../../ui/logview.js';
import { table } from '../../ui/table.js';
import { byteSize, facts, loadInto, runApi, selectField, unavailable, withUnit } from './common.js';

const units = { x: 'm', y: 'm', yaw: 'rad', vx: 'm/s', vy: 'm/s', wz: 'rad/s', speed: 'm/s',
  progress_m: 'm', e_y_m: 'm', e_psi_rad: 'rad', u_mps: 'm/s', target_u_mps: 'm/s',
  solve_us: 'µs', publication_gate_elapsed_ms: 'ms', end_to_end_control_ms: 'ms' };

function bagTopics(run, info, signal) {
  const topicList = h('div'), chartHost = h('div');
  let active, selected, filter = '';
  function choose(topic) {
    if (!topic.decodable) return;
    selected = topic.name;
    const host = h('div', { class: 'run-stack' });
    function open(field) {
      active?.abort();
      active = new AbortController();
      const scope = AbortSignal.any([signal, active.signal]);
      const data = api.get(runApi(run.id, '/bag/topic', { name: topic.name, field, max_points: 2000 }), { signal: scope });
      return loadInto(host, data, ({ t_s, values, fields }) => {
        if (!fields.length) return card({ body: unavailable('No recorded fields', 'The recording contains no numeric fields for this topic.') });
        const grouped = Map.groupBy(fields, (key) => units[key] ?? (
          /(?:lap_time|last_lap_time|best_lap_time)$/.test(topic.name) ? 's' : /\bsteering(?:_command)?$/.test(topic.name) ? 'rad' : ''));
        return h('div', { class: 'run-stack' }, [...grouped].flatMap(([unit, keys]) => {
          const charts = [];
          for (let at = 0; at < keys.length; at += 8) {
            charts.push(lineChart({ title: keys.length > 8 ? `${topic.name} · ${keys[at]}–${keys[Math.min(at + 7, keys.length - 1)]}` : topic.name,
              unit, signal: scope, xLabel: 'Recorder time (s)', xTime: true,
              status: !t_s.length ? 'No recorded samples for this topic.' : undefined,
              series: keys.slice(at, at + 8).map((key, color) => ({
                name: key, x: t_s, y: values[key], color, mode: ['Bool', 'Int32'].includes(topic.decoder) ? 'step' : 'line',
              })),
            }).el);
          }
          return charts;
        }));
      }, scope, 'Topic unavailable');
    }
    const picker = selectField('Field', [['', 'All fields'], ...topic.fields.map((key) => [key, key])], open);
    chartHost.replaceChildren(h('div', { class: 'run-toolbar surface' }, h('strong', { class: 'mono' }, selected), picker), host);
    open('');
  }
  const drawTopics = () => topicList.replaceChildren(table({
    sort: { key: 'name', direction: 'asc' },
    rows: info.topics.filter((row) => `${row.name} ${row.type}`.toLowerCase().includes(filter)),
    columns: [
      { key: 'name', label: 'Topic', render: (name, row) => row.decodable
        ? h('button', { type: 'button', class: 'table-link bag-topic mono', onclick: () => choose(row) },
          name, h('span', { class: 'bag-topic-chevron', 'aria-hidden': 'true' }, '›'))
        : h('span', { class: 'bag-topic mono' }, name) },
      { key: 'type', label: 'Message type' },
      { key: 'decoder', label: 'Decoding', render: (value) => value ? badge(value, 'info') : badge('Metadata only') },
      { key: 'count', label: 'Messages', numeric: true },
      { key: 'rate_hz', label: 'Rate', numeric: true, render: (value) => withUnit(value, 'Hz', 1) },
      { key: 'fields', label: 'Fields', sortable: false, render: (values) => values.join(', ') || '—' },
    ], empty: unavailable('No matching topics', 'Change the topic or message-type filter.'),
  }));
  drawTopics();
  return h('div', { class: 'run-stack' }, card({ title: 'Bag facts', body: facts([
    ['Format', info.format], ['Files', info.files.join(', ')], ['Size', byteSize(info.size_bytes)],
    ['Duration', withUnit(info.duration_s, 's', 2)], ['Start', Number.isFinite(info.start_epoch_s) ? dateTime(new Date(info.start_epoch_s * 1000)) : '—'],
    ['Topics', info.topics.length], ['Messages', info.messages],
  ]) }), card({ title: 'Topics', actions: h('input', { type: 'search', 'aria-label': 'Filter topics', placeholder: 'Filter topics',
    oninput: (event) => { filter = event.target.value.toLowerCase(); drawTopics(); } }), body: topicList }), chartHost);
}

export function bagTab(run, signal) {
  const host = h('div');
  host.ready = loadInto(host, api.get(runApi(run.id, '/bag'), { signal }), (info) => bagTopics(run, info, signal),
    signal, 'Recording unavailable');
  return host;
}

const sources = [
  ['watcher', 'Watcher'], ['controller', 'Controller'], ['simulator', 'Simulator'],
  ['recorder', 'Recorder'], ['analysis', 'Analysis'], ['reset', 'Reset'], ['cpu_isolation', 'CPU isolation'],
];

export function logs(run, signal) {
  const container = h('div');
  let view, source = 'watcher';
  function open(name) {
    view?.destroy();
    source = name;
    view = logview({
      label: `${sources.find(([key]) => key === name)[1]} log`, tools: true,
      fetch: async (offset) => {
        const response = await api.get(runApi(run.id, '/logs/' + name, { offset }), { signal });
        return { ...response, finished: run.state !== 'running' && response.next_offset >= response.size };
      },
    });
    container.replaceChildren(view);
  }
  const files = new Set(run.files.map(({ name }) => name));
  const options = sources.filter(([name]) => name === 'analysis' || files.has(name + (name === 'cpu_isolation' ? '.txt' : '.log')));
  if (!options.length || run.source === 'imported') return card({ body: unavailable('No run logs', 'Run logs appear for simulation trials.') });
  if (!options.some(([key]) => key === source)) source = options[0][0];
  const el = h('div', { class: 'run-stack' },
    h('div', { class: 'run-toolbar surface' }, selectField('Log source', options, open, source)), container);
  signal.addEventListener('abort', () => view?.destroy(), { once: true });
  open(source);
  el.ready = view.ready;
  return el;
}
