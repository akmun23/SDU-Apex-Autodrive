import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { ago, dateTime } from '../../core/format.js';
import { systemState, trackReady } from '../../core/store.js';
import { lineChart } from '../../charts/chart.js';
import { mapView } from '../../map/mapview.js';
import { badge, button, card, kpi } from '../../ui/primitives.js';
import { field, number, select } from '../../ui/form.js';
import { logview } from '../../ui/logview.js';
import { table } from '../../ui/table.js';
import { detailHref, toBase64 } from '../maps/model.js';
import { referenceLayer } from '../runs/common.js';
import {
  describeSearch, exportBody, fixed, improvement, lapProgress, lineUrl, margin, phaseLabels, searchDelay, seedChoices, seedKey, seedLabel, shownWitness, startBody,
  recentAttempts, verifiedWitnesses, workStatus,
} from './model.js';

const base = '/api/optimizer';
const note = (...text) => h('p', { class: 'secondary opt-note' }, ...text);
const option = (value, label) => h('option', { value }, label);
const sha = (value) => value ? h('details', null, h('summary', null, value.slice(0, 12)), h('code', null, value)) : '—';
const numeric = (key, label, render = (v) => v ?? '—') => ({ key, label, numeric: true, render });
const lap = numeric('lap_s', 'Lap (s)', (v) => fixed(v));
const extra = numeric('extra_mm', 'Extra (mm)', margin);
const proof = { key: 'witness_sha', label: 'SHA-256', render: sha };
const disclosure = (label, ...body) => h('details', { class: 'surface opt-disclosure' },
  h('summary', null, label), h('div', { class: 'opt-stack' }, body));

function recent(run) {
  const rows = recentAttempts(run);
  return rows.length ? h('ol', { class: 'opt-feed' }, rows.map((row) => h('li', null,
    h('strong', null, row.verified ? (row.kind === 'verified_margin'
      ? `${margin(row.extra_mm)} mm extra clearance at ${fixed(row.lap_s)} s`
      : row.kind === 'verified_distributed_margin' ? `Clearance by sector verified at ${fixed(row.lap_s)} s`
      : `${fixed(row.lap_s)} s verified`)
      : row.solver === 'sidecar handoff' ? 'Main attempt handed over' : 'No verified lap from this attempt'),
    h('span', { class: 'secondary' }, [row.lane,
      !row.verified && Number.isFinite(row.target_ms) ? `target ${fixed(row.target_ms / 1000)} s` : '',
      Number.isFinite(row.paid_s) ? `${fixed(row.paid_s, 1)} s elapsed` : '',
    ].filter(Boolean).join(' · ')))))
    : note('Completed attempts and verified alternatives will appear here, newest first.');
}


function graphicSlot() {
  const el = h('div', { class: 'opt-graphic' });
  let key, graphic;
  return {
    el,
    set(next, make, force = false) {
      if (key === next || (!force && graphic && (el.matches(':hover') || el.contains(document.activeElement)
        || el.querySelector('.chart-table:not([hidden])')))) return;
      this.destroy();
      graphic = make();
      key = next;
      el.replaceChildren(graphic.el);
    },
    destroy() { graphic?.destroy(); graphic = null; key = null; el.replaceChildren(); },
  };
}

function reconcile(node, key, build) {
  if (node.dataset.key === key) return;
  node.dataset.key = key;
  node.replaceChildren(...[build()].flat());
}

function attempts(rows) {
  return table({ rows, sort: false, empty: note('Waiting for the first candidate.'), columns: [
    numeric('paid_s', 'Elapsed (s)', (v) => fixed(v, 2)), numeric('target_ms', 'Target (ms)'), numeric('cut_ms', 'Cut (ms)'),
    { key: 'solver', label: 'Solver' }, numeric('iterations', 'Iterations'),
    numeric('last_defect', 'Last defect', (v) => v?.toExponential(3) ?? '—'),
    { key: 'verified', label: 'Replay', render: (ok, row) => ok ? badge('Verified', 'ok')
      : row.refused || (row.witness ? 'Check witness file' : 'Unverified') },
    lap, extra, { key: 'witness', label: 'Witness' }, proof,
  ] });
}

function sectorTable(row) {
  if (!row?.clearance) return null;
  const rows = row.clearance.sectors.map((sector, i) => ({ ...sector, sector: i, widest: row.widest_sectors?.includes(i) ? 'Yes' : '—' }));
  return h('div', { class: 'opt-stack' },
    note(`Clearance above the 50 mm requirement, by route sector. Statistics are weighted by distance along the replayed lap. Mean sector 10th percentile · ${fixed(row.clearance.mean_p10_mm, 2)} mm.`),
    table({ rows, sort: false, columns: [
      numeric('sector', 'Sector'), numeric('length_m', 'Length (m)', (v) => fixed(v, 2)),
      ...[['min_mm', 'Minimum'], ['p10_mm', '10th percentile'], ['p25_mm', '25th percentile'], ['median_mm', 'Median']]
        .map(([key, label]) => numeric(key, `${label} (mm)`, (v) => fixed(v, 2))),
      { key: 'widest', label: 'Widest verified here' },
    ] }));
}

function details(run) {
  const { proposal, baseline } = run;
  return h('div', { class: 'opt-stack' },
    h('p', { role: 'status', class: run.phase === 'failed' ? 'opt-error' : 'opt-note' }, describeSearch(run)),
    note([run.map_id, run.direction, run.workers != null && `${run.workers} ${run.workers === 1 ? 'worker' : 'workers'}`, run.resume_source && `Input · ${run.resume_source}`,
      run.last_target_ms != null && `Last target · ${run.last_target_ms} ms`].filter(Boolean).join(' · ')),
    run.note?.phase ? note(`Phase · ${run.note.phase}${run.note.reason ? ` · ${run.note.reason}` : ''}`) : null,
    proposal ? note(`Proposal at ${fixed(proposal.paid_s, 2)} s · Proxy score ${fixed(proposal.score)} · Profile SHA-256 `,
      h('code', null, proposal.profile_sha)) : null,
    baseline ? note(`Replay baseline · ${fixed(baseline.lap_s)} s · ${margin(baseline.extra_mm)} mm · Proof at ${fixed(baseline.proof_paid_s, 2)} s`,
      baseline.verified ? ' · Verified' : ' · Witness missing or changed') : null,
    run.map_sha256 ? h('details', { class: 'opt-details' }, h('summary', null, 'Map SHA-256'),
      h('code', { class: 'opt-path' }, run.map_sha256)) : null);
}

export default function optimizer({ signal, setTitle }) {
  setTitle('Optimizer');
  let selected, current, timer, epoch = 0, pending = false, log, logJob, stopping;
  let seeds = [], runs = [], busy = false, maps = [], picked, view, viewMap, shownKey, lineEpoch = 0;
  const lines = new Map();
  const map = select({ options: [], onchange: retarget });
  const approvedDirection = (id = map.value) => maps.find((entry) => entry.id === id)?.optimizer_direction;
  const directionText = note();
  const budget = number({ min: 1, step: 'any', value: 600, required: true });
  const workers = number({ min: 1, max: 16, step: 1, value: 1, required: true });
  const power = note();
  systemState.subscribe(({ data }) => {
    power.textContent = `Power profile · ${data?.host?.power_profile || 'Unknown'}. A throttled CPU can complete fewer attempts. Performance is recommended.`;
  }, signal);
  const seed = select({ options: [], onchange: chooseSeed });
  const file = h('input', { type: 'file', accept: '.npz', class: 'input' });
  const upload = field({ label: 'Import NPZ for replay', input: file, hint: 'Up to 2,000,000 bytes. Studio stores a private copy.' });
  upload.hidden = true;
  const start = button({ label: 'Start search', variant: 'primary', icon: 'play', disabled: true, onclick: launch });
  const error = h('p', { class: 'opt-error', role: 'alert', hidden: true });
  const connection = h('p', { class: 'opt-error', role: 'status', hidden: true });
  const advisory = note();
  const setup = card({ title: 'Search setup', subtitle: 'Start from a ROS map or replay a witness on the same map, route and model build.',
    body: h('div', { class: 'opt-stack' },
      h('div', { class: 'opt-pair' },
        h('div', { class: 'opt-stack' },
          field({ label: 'Map', input: map, hint: h('a', { href: '#/maps' }, 'Import a map in Maps & lines') }),
          directionText),
        h('div', { class: 'opt-stack' },
          field({ label: 'Wall-clock budget (s)', input: budget,
            hint: 'At least 1 s, including build and replay. The optimizer reserves time for final proof.' }),
          field({ label: 'Evaluation workers', input: workers,
            hint: 'Up to 16 workers. The optimizer can try another candidate alongside the main search.' }),
          power,
          field({ label: 'Starting point', input: seed }), upload)),
      h('div', { class: 'opt-actions' }, start, advisory), error) });
  const picker = select({ options: [], onchange: () => { selected = picker.value; refresh(); } });
  const selection = field({ label: 'Search run', input: picker });
  const setupPanel = disclosure('Set up a search', setup);
  const metrics = h('div', { class: 'opt-kpis' });
  const quiet = note();
  const header = h('div'), candidates = h('div'), witnesses = h('div'), output = h('div'),
    recentHost = h('div'), tech = h('div');
  const chart = graphicSlot();
  const lineChoice = select({ options: [], onchange: () => { picked = lineChoice.value; showLine(current); } });
  const lineStatus = note();
  const overlay = h('input', { type: 'checkbox', onchange: () => showLine(current) });
  const overlayLabel = h('label', { class: 'opt-actions' }, overlay, 'Show first verified line');
  const lineHost = h('div');
  const sectors = h('div');
  const racelineCard = card({ title: 'Raceline on the map', subtitle: 'The best verified line is shown by default. Colour shows planned speed.',
    body: h('div', { class: 'opt-stack' }, field({ label: 'Verified line', input: lineChoice }), overlayLabel, lineStatus, lineHost, disclosure('Wall clearance by sector', sectors)) });
  const exported = h('p', { class: 'opt-note', role: 'status', hidden: true });
  const archive = disclosure('Verified files and export', exported, witnesses);
  const diagnostics = disclosure('Technical details and logs', tech, chart.el,
    card({ title: 'Main attempt history · newest first', body: candidates }), output);
  diagnostics.addEventListener('toggle', () => showLog(diagnostics.open ? current?.job_id : null));
  const results = h('div', { class: 'opt-stack', hidden: true }, header, quiet, metrics,
    card({ title: 'Recent activity · newest first', body: recentHost }), racelineCard, archive, diagnostics);
  const el = h('div', { class: 'opt-page opt-stack' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Optimizer'),
      h('p', { class: 'secondary' }, 'Find and verify racelines. Follow the active search or open a previous run.')),
    connection, setupPanel, selection, results);


  async function showLine(run) {
    const row = run && shownWitness(run, picked);
    reconcile(sectors, JSON.stringify([row?.witness_sha, row?.clearance, row?.widest_sectors]), () => sectorTable(row));
    const item = maps.find((m) => m.id === (run?.map_id || map.value));
    const source = row && `${run.id}/${row.witness}/${row.witness_sha}`;
    const initial = run?.initial;
    const canOverlay = Boolean(initial && row && initial.witness_sha !== row.witness_sha);
    overlayLabel.hidden = !canOverlay;
    const overlayRow = canOverlay && overlay.checked ? initial : null;
    const key = `${source}/${item?.id}/${overlayRow?.witness_sha ?? ''}`;
    if (row) lineChoice.value = row.witness;
    if (row && key === shownKey) return;
    const ticket = ++lineEpoch;
    shownKey = null;
    lineChoice.disabled = !row;
    if (!row) {
      lineStatus.textContent = 'The raceline appears when the first witness is verified.';
      lineHost.replaceChildren();
      view = viewMap = null;
      return;
    }
    try {
      if (!item) throw new Error('The map of this search is not in Maps & lines.');
      if (!lines.has(source)) lines.set(source, api.get(lineUrl(run.id, row), { signal }));
      const path = await lines.get(source);
      let comparison = null;
      let comparisonError = false;
      if (overlayRow) {
        const firstKey = `${run.id}/${overlayRow.witness}/${overlayRow.witness_sha}`;
        if (!lines.has(firstKey)) lines.set(firstKey, api.get(lineUrl(run.id, overlayRow), { signal }));
        try { comparison = await lines.get(firstKey); }
        catch { lines.delete(firstKey); comparisonError = true; }
      }
      if (ticket !== lineEpoch || signal.aborted) return;
      const layers = [referenceLayer(path, path.speed, 'm/s', 'Planned speed')];
      if (comparison) layers.unshift({ ...referenceLayer(comparison, comparison.speed, '', 'First verified line'), values: null, dash: [6, 4], color: 1 });
      if (view && viewMap === item.id) view.setLayers(layers);
      else {
        view = mapView({ map: item, layers, signal, title: 'Witness raceline', cropToTrack: true });
        viewMap = item.id;
        lineHost.replaceChildren(view.el);
      }
      shownKey = comparisonError ? null : key;
      lineStatus.textContent = `${fixed(row.lap_s)} s · ${margin(row.extra_mm)} mm above the 50 mm requirement${comparisonError ? ' · Could not load the first verified line.' : ''}`;
    } catch (reason) {
      lines.delete(source);
      if (ticket !== lineEpoch || signal.aborted) return;
      lineStatus.textContent = reason.message;
      lineHost.replaceChildren();
      view = viewMap = null;
    }
  }

  /** A new map keeps "Map only" or an import, and drops a witness that no longer fits. */
  function retarget() {
    controls();
    renderSeeds(['', 'import'].includes(seed.value) ? seed.value : '');
    chooseSeed();
  }

  function chooseSeed() {
    upload.hidden = seed.value !== 'import';
    const item = seeds.find((s) => seedKey(s) === seed.value);
    if (item?.map_id) map.value = item.map_id;
    error.hidden = Boolean(map.value);
    if (!map.value) error.textContent = 'Select the original map for this witness.';
    controls();
  }

  function resume(row) {
    if (current.map_id) map.value = current.map_id;
    controls();
    renderSeeds(seedKey({ ...row, run: current.id }));
    chooseSeed();
    setupPanel.open = true;
    budget.focus();
    setupPanel.scrollIntoView({ block: 'nearest' });
  }

  function controls() {
    const direction = approvedDirection();
    directionText.textContent = direction
      ? `Driving direction: ${direction} (set by the map).`
      : 'Driving direction not confirmed. Add the map with its known driving direction to start a search.';
    start.disabled = busy || pending || !direction || seed.selectedIndex < 0;
    advisory.textContent = pending ? 'Checking the toolchain and starting the job…'
      : busy ? 'Wait for the Unity trial to finish or stop it from Jobs.' : 'Runs on this CPU. Unity trials must wait until the search ends.';
  }

  async function launch() {
    if (pending) return;
    pending = true;
    error.hidden = true;
    controls();
    try {
      const item = seeds.find((s) => seedKey(s) === seed.value);
      const body = startBody(map.value, budget.valueAsNumber, item, workers.valueAsNumber);
      if (seed.value === 'import') {
        const input = file.files[0];
        if (!input || !/\.npz$/i.test(input.name) || !input.size || input.size > 2000000) {
          throw new Error('Choose a nonempty .npz witness up to 2,000,000 bytes.');
        }
        body.upload = { name: input.name, data: toBase64(await input.arrayBuffer()) };
      }
      const result = await api.post(base + '/start', body);
      selected = result.id;
      await refresh();
    } catch (reason) {
      error.textContent = reason.message;
      error.hidden = false;
    } finally {
      pending = false;
      controls();
    }
  }

  function exportButton(run, row) {
    const trigger = button({ label: 'Export raceline', size: 'small', onclick: () => exportLine(run, row, trigger) });
    return trigger;
  }

  async function exportLine(run, row, trigger) {
    trigger.disabled = true;
    exported.hidden = false;
    exported.replaceChildren(`Replaying ${row.witness} and writing its raceline…`);
    try {
      const { raceline } = await api.post(`${base}/${encodeURIComponent(run)}/export`,
        exportBody(row, current.map_id ? undefined : map.value));
      exported.replaceChildren(`Added ${raceline.name} to Maps & lines as a candidate. `,
        h('a', { href: `#/sim?raceline=${encodeURIComponent(raceline.id)}` }, 'Use in simulator'), ' · ',
        raceline.map_id ? h('a', { href: detailHref(raceline.map_id, [raceline.id]) }, 'Open in Maps & lines') : null);
    } catch (reason) {
      exported.replaceChildren(reason.status === 409 && reason.message.includes('already exists')
        ? `${row.witness} was exported before. Find it in Maps & lines or the Simulator.` : reason.message);
    } finally {
      trigger.disabled = false;
    }
  }

  async function stop(id) {
    stopping = id;
    render(current);
    try {
      await api.post(`/api/jobs/${encodeURIComponent(id)}/stop`, {});
    } catch (reason) {
      stopping = null;
      error.textContent = reason.message;
      error.hidden = false;
    }
    await refresh();
  }

  function showLog(id) {
    if (logJob === id) return;
    log?.destroy();
    logJob = id;
    output.replaceChildren();
    if (id) {
      log = logview({ label: 'Raw optimizer log',
        fetch: (offset) => api.get(`/api/jobs/${encodeURIComponent(id)}/log?offset=${offset}`, { signal }) });
      output.append(log);
    }
  }

  function render(run) {
    const changed = run?.id !== current?.id;
    if (changed) { picked = undefined; overlay.checked = false; }
    current = run;
    results.hidden = !run;
    showLog(diagnostics.open ? run?.job_id : null);
    if (!run) { setupPanel.open = true; return; }
    if (changed) setupPanel.open = false;
    const { points, series } = lapProgress(run);
    const { id, phase, job_id: job, best, elapsed_s: elapsed, budget_s: limit } = run;
    const active = ['running', 'queued'].includes(run.job_state);
    const status = workStatus(run);
    const approved = approvedDirection(run.map_id);
    const incompatible = Boolean(approved && run.direction && approved !== run.direction);
    const pendingHandoff = !run.log_limited && best && (run.proof_updates ?? []).some((row) => row.kind === 'verified_direct_sidecar'
      && row.witness_sha === best.witness_sha) && best.witness_sha !== run.promoted?.witness_sha;
    reconcile(header, JSON.stringify([id, phase, run.job_state, stopping, best, run.proposal, run.baseline,
      run.last_target_ms, run.stop, run.failure, status, run.promoted, pendingHandoff, run.log_limited, run.log_backlog, incompatible]), () => card({ title: 'Search progress',
      actions: h('div', { class: 'opt-actions' }, badge(phaseLabels[phase], phase === 'failed' ? 'bad' : active ? 'info' : 'neutral'),
        active ? button({ label: stopping === job ? 'Stopping…' : 'Stop', icon: 'stop',
          disabled: stopping === job || run.job_state !== 'running', onclick: () => stop(job) })
          : best && !incompatible ? button({ label: 'Continue from best', onclick: () => resume(best) }) : null),
      body: h('div', { class: 'opt-stack' },
        note(status.length ? status.join(' · ') : describeSearch(run)),
        incompatible ? note('This older search used a different direction. Its files can be inspected but not continued or exported.') : null,
        run.promoted ? note(active
          ? `Last recorded handoff: accepted the verified ${fixed(run.promoted.lap_s)} s parallel result.`
          : `Accepted parallel result: ${fixed(run.promoted.lap_s)} s.`) : null,
        pendingHandoff ? note(active
          ? 'The fastest verified line came from the parallel search. The log does not yet show a handoff.'
          : 'The fastest verified line came from the parallel search. No handoff was recorded.') : null,
        run.log_limited ? note(`${run.log_backlog ? 'Studio is catching up with the search log.' : 'The search exceeded the evidence display limit. Some newer results may be missing.'} See ${job ? 'the raw job log' : 'run.jsonl in the search folder'} for newer events.`) : null) }));
    reconcile(tech, JSON.stringify([run.id, run.note, run.proposal, run.baseline, run.last_target_ms, run.stop]),
      () => details(run));
    reconcile(recentHost, JSON.stringify(recentAttempts(run)), () => recent(run));
    quiet.hidden = !active || !run.logged_at;
    quiet.textContent = `Last log entry ${ago(run.logged_at * 1000)}. A quiet log does not tell us whether the current attempt is stalled.`;
    const clock = limit == null ? fixed(elapsed, 1) : `${fixed(elapsed, 1)} / ${limit}`;
    const delta = improvement(run.initial, best);
    const timeHint = delta && `First: ${fixed(run.initial.lap_s)} s · ${delta.timeMs
      ? `${Math.abs(delta.timeMs)} ms ${delta.timeMs > 0 ? 'faster' : 'slower'}` : 'same time'}`;
    const marginHint = delta && `First: ${margin(run.initial.extra_mm)} mm · ${delta.extraMm
      ? `${fixed(Math.abs(delta.extraMm))} mm ${delta.extraMm > 0 ? 'more' : 'less'}` : 'same clearance'}`;
    reconcile(metrics, JSON.stringify([best, clock, timeHint, marginHint, limit]), () => [
      kpi({ label: 'Best verified lap', value: fixed(best?.lap_s), unit: 's', hint: timeHint }),
      kpi({ label: 'Extra above 50 mm', value: margin(best?.extra_mm), unit: 'mm', hint: marginHint }),
      kpi({ label: limit == null ? 'Elapsed' : 'Elapsed / budget', value: clock, unit: 's' }),
    ]);
    chart.set(JSON.stringify([id, points]), () => lineChart({
      title: 'Verified laps over time', xLabel: 'Elapsed wall time (s)', unit: 's', series: [series], markers: points,
      status: points.length ? null : 'No verified laps with elapsed times yet.',
    }), changed);
    reconcile(lineChoice, JSON.stringify([id, run.witnesses]), () => verifiedWitnesses(run).map((row) => option(row.witness,
      `${fixed(row.lap_s)} s · ${margin(row.extra_mm)} mm${row.witness === best?.witness ? ' · Best' : ''}`)));
    showLine(run);
    reconcile(candidates, JSON.stringify([id, run.candidates]), () => attempts([...run.candidates].reverse()));
    reconcile(witnesses, JSON.stringify([id, run.witnesses, incompatible]), () => table({
      rows: run.witnesses, empty: note('No witness files yet.'), columns: [
        { key: 'witness', label: 'File' }, { key: 'verified', label: 'Status', render: (ok) =>
          ok ? badge('Verified', 'ok') : badge('Unverified', 'warn') }, lap, extra,
        { key: 'clearance', label: 'Sector p10 mean (mm)', numeric: true, sortable: false,
          render: (value) => value ? fixed(value.mean_p10_mm, 2) : '—' },
        { key: 'widest_sectors', label: 'Widest in sectors', sortable: false,
          render: (value) => value?.length ? value.join(', ') : '—' }, proof,
        { key: 'actions', label: 'Actions', sortable: false, render: (_, row) => h('div', { class: 'opt-actions' },
          row.verified && !incompatible ? button({ label: 'Continue', size: 'small', onclick: () => resume(row) }) : null,
          row.verified && !incompatible ? exportButton(id, row) : null,
          row.witness_sha ? h('a', { href: `${base}/${encodeURIComponent(id)}/witness/${encodeURIComponent(row.witness)}`,
            download: row.witness }, 'Download') : 'File unavailable or over size limit') },
      ],
    }));
  }

  /** Starting points that suit the chosen map and direction only: the few fastest, not every witness ever found. */
  function renderSeeds(keep) {
    const previous = keep ?? (seed.options.length && seed.selectedIndex < 0 ? null : seed.value);
    const direction = approvedDirection();
    const choices = direction ? seedChoices(seeds, map.value, direction, previous) : [];
    reconcile(seed, JSON.stringify([map.value, direction, choices]), () => [option('', 'Map only'),
      option('import', 'Import an external .npz…'), ...choices.map((item) => option(seedKey(item), seedLabel(item)))]);
    if (previous == null) seed.selectedIndex = -1;
    else seed.value = previous;
    if (previous && seed.selectedIndex < 0) {
      error.textContent = 'The selected witness is not on this map and direction. Choose a starting point again.';
      error.hidden = false;
    }
    controls();
  }

  async function refresh() {
    clearTimeout(timer);
    if (signal.aborted) return;
    const ticket = ++epoch;
    try {
      const data = await api.get(base + (selected ? '?run=' + encodeURIComponent(selected) : ''), { signal });
      if (ticket !== epoch || signal.aborted) return;
      runs = data.runs;
      seeds = data.seeds;
      busy = data.trial_active;
      connection.hidden = true;
      renderSeeds();
      reconcile(picker, JSON.stringify(runs), () => runs.length ? runs.map((run) => option(run.id,
        [run.started ? dateTime(run.started) : 'CLI', run.map_id, phaseLabels[run.phase],
          run.best && `${fixed(run.best.lap_s)} s`, run.id].filter(Boolean).join(' · '))) : option('', 'No searches yet'));
      picker.disabled = !runs.length;
      selected = data.current?.id;
      picker.value = selected ?? '';
      render(data.current);
      controls();
    } catch (reason) {
      if (ticket !== epoch || signal.aborted) return;
      if (reason.status === 404) selected = null;
      connection.textContent = reason.message;
      connection.hidden = false;
    } finally {
      if (ticket === epoch && !signal.aborted) timer = setTimeout(refresh, searchDelay(runs));
    }
  }

  function destroy() {
    clearTimeout(timer);
    epoch++;
    showLog(null);
    chart.destroy();
    lineEpoch++;
  }

  async function loadMaps() {
    try {
      ({ maps } = await api.get('/api/maps', { signal }));
      const value = map.value || 'practice';
      map.replaceChildren(...maps.map((m) => option(m.id, `${m.name} · ${m.source}`)));
      if (!maps.length) map.append(option('', 'Add a map in Maps & lines'));
      if (maps.some((m) => m.id === value)) map.value = value;
      renderSeeds();
      render(current);
    } catch (reason) {
      error.textContent = reason.message;
      error.hidden = false;
    }
  }

  trackReady(signal, Promise.all([refresh(), loadMaps()]));
  return { el, destroy };
}
