import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { dateTime } from '../../core/format.js';
import { trackReady } from '../../core/store.js';
import { sparkline } from '../../charts/sparkline.js';
import { button, card } from '../../ui/primitives.js';
import { table } from '../../ui/table.js';
import { outcomeBadge, outcomes, byteSize, delta, deltaTone, link, loadInto, pills, referenceDelta,
  runHref, short, trackName, unavailable, withUnit } from './common.js';

export function listTable(runs, navigate) {
  const selected = new Set();
  const toolbar = h('div', { class: 'run-toolbar' });
  const result = h('div', { class: 'run-catalog-table' });
  const summary = h('span', { class: 'secondary', role: 'status' });
  const compare = button({ label: 'Compare', variant: 'primary', size: 'small', disabled: true, onclick: () =>
    navigate(`/runs/compare?ids=${encodeURIComponent([...selected].join(','))}`) });
  let track = 'all', outcome = 'all', search = '';
  const count = h('span', { class: 'secondary', role: 'status' });
  function selection() {
    compare.disabled = selected.size < 2;
    compare.querySelector('span').textContent = selected.size ? `Compare (${selected.size})` : 'Compare';
    summary.textContent = selected.size >= 8 ? '8 runs selected' : '';
    result.querySelectorAll('input[type="checkbox"]').forEach((input) => { input.disabled = selected.size >= 8 && !input.checked; });
  }
  toolbar.append(h('label', { class: 'run-select' }, h('span', null, 'Search runs'),
    h('input', { type: 'search', placeholder: 'Run ID', oninput: (event) => { search = event.target.value.toLowerCase(); render(); } })),
  h('div', { class: 'run-toolbar-actions' }, count, summary, compare));
  const trackOptions = [...new Set(runs.map((run) => run.track).filter(Boolean))].sort();
  const kindOptions = [...new Set(runs.map((run) => run.outcome.kind))];
  const filters = h('div', { class: 'run-filters' },
    pills('Track', [['all', 'All tracks'], ...trackOptions.map((name) => [name, trackName(name)]),
      ...(runs.some((run) => run.source === 'imported') ? [['imported', 'Imported']] : [])], track, (value) => { track = value; render(); }),
    pills('Outcome', [['all', 'All outcomes'], ...kindOptions.map((kind) => [kind, outcomes[kind]?.[0] ?? kind])],
      outcome, (value) => { outcome = value; render(); }));
  function render() {
    const rows = runs.filter((run) => run.id.toLowerCase().includes(search)
      && (track === 'all' || run.track === track || track === 'imported' && run.source === 'imported')
      && (outcome === 'all' || run.outcome.kind === outcome))
      .map((run) => ({ ...run, kind: run.outcome.kind, change: referenceDelta(run), bytes: run.bag.size_bytes,
        sha: run.commit.sha }));
    count.textContent = `${rows.length} of ${runs.length} runs`;
    result.replaceChildren(table({
      columns: [
        { key: 'compare', label: 'Select', sortable: false, render: (_, run) => h('input', { type: 'checkbox',
          checked: selected.has(run.id), 'aria-label': `Select ${run.id} for comparison`, onchange: (event) => {
            if (event.target.checked) selected.add(run.id);
            else selected.delete(run.id);
            selection();
          },
        }) },
        { key: 'id', label: 'Run ID', render: (id) => h('a', { class: 'table-link run-id mono', href: runHref(id), title: id }, id) },
        { key: 'track', label: 'Track', render: (name, run) => name ? trackName(name) : run.source === 'imported' ? 'Imported' : '—' },
        { key: 'kind', label: 'Outcome', render: outcomeBadge },
        { key: 'scored_laps', label: 'Scored laps', numeric: true, render: (done, run) => `${done} / ${run.target_laps == null ? '—' : Math.max(0, run.target_laps - 1)}` },
        { key: 'best_lap_s', label: 'Best lap', numeric: true, render: (value) => withUnit(value, 's') },
        { key: 'mean_scored_lap_s', label: 'Mean scored', numeric: true, render: (value) => withUnit(value, 's') },
        { key: 'change', label: 'Δ vs reference', numeric: true, render: (value) => Number.isFinite(value)
          ? h('span', { class: 'run-delta', dataset: { tone: deltaTone(value) } }, `${delta(value)} s`) : '—' },
        { key: 'sha', label: 'Commit', render: (value) => h('span', { class: 'mono', title: value }, short(value)) },
        { key: 'created', label: 'Created', render: dateTime },
        { key: 'bytes', label: 'Bag size', numeric: true, render: byteSize },
        { key: 'spark', label: 'Lap trend', sortable: false, render: (_, run) => sparkline(run.laps.map((lap) => lap.time_s)) },
      ],
      rows, sort: { key: 'created', direction: 'desc' },
      onRowClick: (run) => navigate(runHref(run.id)),
      empty: unavailable('No matching runs', 'Change the track, outcome or search filter.'),
    }));
    selection();
  }
  render();
  return h('section', { class: 'card run-catalog' }, toolbar, filters, result);
}

export default function runsPage({ signal, setTitle, navigate }) {
  setTitle('Recordings');
  const body = h('div', { class: 'run-stack' });
  const ready = loadInto(body, api.get('/api/runs', { signal }), ({ runs }) => {
    const complete = runs.filter((run) => run.outcome.kind === 'complete').length;
    return h('div', { class: 'run-stack' },
      h('header', { class: 'run-page-heading' }, h('h1', null, 'Recordings'),
        h('p', { class: 'secondary' }, `${runs.length} recordings · ${complete} complete · ${runs.filter((run) => run.analysis.report).length} analyzed`)),
      runs.length ? listTable(runs, navigate) : card({ body: unavailable('No recordings yet', 'Unity trials save their recordings here automatically.',
        link('Run Unity', '#/sim', 'primary')) }));
  }, signal, 'Runs unavailable');
  trackReady(signal, ready);
  return body;
}

export function latestRuns({ runs }) {
  return card({ title: 'Latest recordings', actions: runs.length ? link('All recordings', '#/runs') : null, body:
    runs.length ? table({ sort: false, rows: runs.slice(0, 5), columns: [
      { key: 'id', label: 'Run ID', render: (id) => h('a', { href: runHref(id), class: 'table-link mono' }, id) },
      { key: 'track', label: 'Track', render: trackName },
      { key: 'outcome', label: 'Outcome', render: ({ kind }) => outcomeBadge(kind) },
      { key: 'best_lap_s', label: 'Best lap', numeric: true, render: (value) => withUnit(value, 's') },
      { key: 'replay', label: 'Replay', render: (_, run) => run.bag.files?.length
        ? link('Replay', runHref(run.id, 'trajectory')) : '—' },
    ] }) : unavailable('No recordings yet', 'The recording appears here after your first Unity trial.') });
}
