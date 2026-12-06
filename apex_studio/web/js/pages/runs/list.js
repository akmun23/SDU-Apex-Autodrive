import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { dateTime } from '../../core/format.js';
import { trackReady } from '../../core/store.js';
import { sparkline } from '../../charts/sparkline.js';
import { button } from '../../ui/button.js';
import { card } from '../../ui/card.js';
import { kpi } from '../../ui/kpi.js';
import { table } from '../../ui/table.js';
import { outcomeBadge, outcomes, byteSize, delta, deltaTone, fixed, link, loadInto, pills, referenceDelta,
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
        { key: 'laps_done', label: 'Laps', numeric: true, render: (done, run) => `${done} / ${run.target_laps ?? '—'}` },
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
  setTitle('Runs');
  const body = h('div', { class: 'run-stack' });
  const ready = loadInto(body, api.get('/api/runs', { signal }), ({ runs }) => {
    const complete = runs.filter((run) => run.outcome.kind === 'complete').length;
    return h('div', { class: 'run-stack' },
      h('header', { class: 'run-page-heading' }, h('h1', null, 'Runs'),
        h('p', { class: 'secondary' }, `${runs.length} recordings · ${complete} complete · ${runs.filter((run) => run.analysis.report).length} analyzed`)),
      runs.length ? listTable(runs, navigate) : card({ body: unavailable('No runs yet', 'Record a simulation trial to inspect telemetry here.',
        link('Open Simulator', '#/sim', 'primary')) }));
  }, signal, 'Runs unavailable');
  trackReady(signal, ready);
  return body;
}

export function latestRuns({ runs, tracks }) {
  if (!runs.length) return h('div', { class: 'full-width' }, card({ title: 'Latest runs',
    body: unavailable('No runs yet', 'Record a simulation trial to see it here.', link('Open Runs', '#/runs')) }));
  const tiles = Object.entries(tracks).flatMap(([track, data]) => {
    const best = runs.filter((run) => run.track === track && Number.isFinite(run.best_lap_s))
      .reduce((winner, run) => !winner || run.best_lap_s < winner.best_lap_s ? run : winner, null);
    if (!best) return [];
    const change = Number.isFinite(data.reference_lap_s) ? best.best_lap_s - data.reference_lap_s : null;
    return [kpi({ label: `${trackName(track)} best`, value: fixed(best.best_lap_s), unit: 's',
      hint: `Reference ${withUnit(data.reference_lap_s, 's')}`, delta: Number.isFinite(change) ? `${delta(change)} s` : null, tone: deltaTone(change) })];
  });
  return h('div', { class: 'full-width run-stack' }, tiles.length ? h('div', { class: 'run-kpis' }, tiles) : null,
    card({ title: 'Latest runs', actions: link('View all runs', '#/runs'), body: table({ sort: false, rows: runs.slice(0, 5), columns: [
      { key: 'id', label: 'Run ID', render: (id) => h('a', { href: runHref(id), class: 'table-link mono' }, id) },
      { key: 'track', label: 'Track', render: trackName },
      { key: 'outcome', label: 'Outcome', render: ({ kind }) => outcomeBadge(kind) },
      { key: 'best_lap_s', label: 'Best lap', numeric: true, render: (value) => withUnit(value, 's') },
      { key: 'delta', label: 'Δ vs reference', numeric: true, render: (_, run) => {
        const change = referenceDelta(run);
        return Number.isFinite(change) ? h('span', { class: 'run-delta', dataset: { tone: deltaTone(change) } }, `${delta(change)} s`) : '—';
      } },
      { key: 'trend', label: 'Lap trend', render: (_, run) => sparkline(run.laps.map((lap) => lap.time_s)) },
    ] }) }));
}
