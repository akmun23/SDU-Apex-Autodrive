import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { ansiStripper, formatNumber } from '../core/format.js';
import { toast } from '../core/toast.js';
import { lineChart } from '../charts/chart.js';
import { mapView } from '../map/mapview.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { checklist } from '../ui/checklist.js';
import { field, segmented, select, textInput } from '../ui/form.js';
import { kpi } from '../ui/kpi.js';
import { modal } from '../ui/modal.js';
import { skeleton } from '../ui/skeleton.js';
import { stepper } from '../ui/stepper.js';
import { table } from '../ui/table.js';
import {
  directions, lapSeries, outcomes, phases, pollDelay, practiceTargets, prepareBody, routeLayers, stageMessages, stages,
} from './optimizer-model.js';

const base = '/api/optimizer';
const steps = ['Map', 'Route', 'Seed', 'Prepare', 'Run'];
const fixed = (value, places = 3) => Number.isFinite(value) ? value.toFixed(places) : '—';
const small = (text) => h('p', { class: 'secondary opt-note' }, text);
const labelAction = (name) => name[0].toUpperCase() + name.slice(1);
const url = (value) => encodeURIComponent(value);
const link = (text, href) => h('a', { class: 'button button-small', href }, text);

export default function optimizer({ signal, setTitle }) {
  setTitle('Optimizer');
  const config = h('div', null, skeleton({ lines: 6, label: 'Loading optimizer setup' }));
  const capability = h('div', { hidden: true });
  const setupError = h('p', { class: 'opt-error', role: 'alert', hidden: true });
  const connection = h('p', { class: 'opt-error', role: 'status', hidden: true });
  const run = h('div', { class: 'opt-run', hidden: true });
  const root = h('div', { class: 'opt-page' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Optimizer'),
      h('p', { class: 'secondary' }, 'Find faster laps in the offline source model. Unity lap times come from Simulator trials.')),
    capability, connection, config, setupError, run);
  let state, maps = [], seeds = [], snapshot = {}, trackData, exports = [], interval, dialog;
  let refreshEpoch = 0, editing = false, step = 0, pending = '', showWorkspace = false, catalogPath = '', online = true;
  let draft = { map: null, route: null, direction: 'clockwise', seed: null };
  let proposal = [], promoted = new Map(), routeMap, preparedDraft;

  function tell(node, text) {
    node.hidden = !text;
    node.textContent = text;
  }

  function banner() {
    const capable = state?.capable;
    const missing = capable && [
      !capable.casadi && 'CasADi', !capable.native_kernel && 'the native kernel toolchain',
    ].filter(Boolean);
    capability.hidden = !missing?.length;
    if (missing?.length) capability.replaceChildren(h('p', { class: 'sim-banner' },
      h('span', null, 'This interpreter lacks ', missing.join(' and '), '. Start Studio with ',
        h('code', null, 'raceline_optimizer/.venv'), '. The ', h('code', null, './apex'),
        ' launcher selects that environment when it is present. Start builds the native kernel with g++.')));
  }

  function schedule() {
    clearTimeout(interval);
    if (!signal.aborted) interval = setTimeout(refresh, pollDelay(state?.status?.phase));
  }

  async function change(path, body, text, completed) {
    if (pending) return;
    pending = text;
    refreshEpoch += 1;
    tell(setupError, '');
    clearTimeout(interval);
    drawSetup();
    drawRun();
    try {
      let result = await api.post(base + path, body);
      while (result.operation && !signal.aborted) {
        await new Promise((resolve) => setTimeout(resolve, 200));
        if (signal.aborted) return;
        result = await api.get(base + '/operations/' + result.operation, { signal });
      }
      if (!signal.aborted) completed(result);
    } catch (error) {
      if (!signal.aborted) tell(setupError, error.message);
    } finally {
      pending = '';
      if (!signal.aborted) await refresh(true);
    }
  }

  async function refresh(redraw = false) {
    if (pending || signal.aborted) return;
    const epoch = ++refreshEpoch;
    try {
      const current = await api.get(base + '/state', { signal });
      if (epoch !== refreshEpoch || signal.aborted) return;
      const before = state?.status;
      const hadPreparedMap = Boolean(trackData?.map);
      state = current;
      if (before?.id !== current.status?.id) {
        selectedReset();
        if (current.status?.id) editing = false;
        else step = 0;
      }
      if (current.status?.id) {
        const [progress, track, candidates] = await Promise.all([
          api.get(base + '/snapshot', { signal }), api.get(base + '/track', { signal }), api.get(base + '/exports', { signal }),
        ]);
        if (epoch !== refreshEpoch || signal.aborted) return;
        if ([progress.revision, track.revision, candidates.revision].every((id) => id === current.status.id)) {
          snapshot = progress;
          trackData = track;
          exports = candidates.exports;
        }
      }
      const reconnect = !online;
      online = true;
      tell(connection, '');
      banner();
      if (reconnect || redraw || config.firstChild?.classList.contains('skeleton') || before?.id !== current.status?.id
          || before?.can_create !== current.status?.can_create || (!editing && !hadPreparedMap && trackData?.map)) drawSetup();
      drawRun();
    } catch (error) {
      if (epoch !== refreshEpoch || signal.aborted) return;
      online = false;
      tell(connection, `${error.message} Retrying automatically.`);
      drawRun();
    } finally {
      if (epoch === refreshEpoch) schedule();
    }
  }

  function selectedReset() {
    snapshot = {};
    trackData = null;
    exports = [];
    promoted = new Map();
    previewTrack.destroy();
  }

  function openCatalog() {
    const body = catalogPath.trim() ? { state_dir: catalogPath.trim() } : {};
    change('/open', body, 'Opening catalog…', (result) => {
      state = result;
      editing = !state.status?.id;
      toast('Optimizer catalog opened.');
    });
  }

  function chooseMap(map) {
    change('/preview', { map_id: map.id }, 'Extracting closed routes…', (result) => {
      draft = { ...draft, map: result.map, route: result.selected_route_id };
      proposal = result.routes;
      step = 1;
    });
  }

  function prepare() {
    change('/prepare', prepareBody(draft, state.status), 'Preparing inputs…', (result) => {
      state.status = result;
      preparedDraft = { ...draft, revision: result.id };
      editing = false;
      selectedReset();
      toast('Inputs prepared.');
    });
  }

  function act(name, expected_revision = state.status.id) {
    change('/action', { name, expected_revision }, `${labelAction(name)} request…`, (result) => {
      state.status = result;
    });
  }

  function confirmStart() {
    const status = state.status;
    dialog = modal({
      title: 'Start offline optimizer?',
      body: [h('p', null, 'Start runs the frozen map, route and seed in a detached worker. The worker continues when the browser closes.'),
        h('pre', { class: 'opt-command' }, workerCommand()),
        small(`Revision ${status.id.slice(0, 8)} · Private working directory inside ${state.catalog_dir}`),
        small('The worker inherits the host environment with Python and dynamic-loader overrides removed.')],
      onClose: () => { dialog.remove(); dialog = null; },
      actions: [button({ label: 'Cancel', onclick: () => dialog.close() }),
        button({ label: 'Start', icon: 'play', variant: 'primary', onclick: () => { dialog.close(); act('start', status.id); } })],
    });
    root.append(dialog);
    dialog.showModal();
  }

  function workerCommand() {
    return `${JSON.stringify(state.capable.python)} -E -s -B <repository>/raceline_optimizer/optimizer_input_campaign.py --worker <revision directory> <owner fd> <token>`;
  }

  function drawSetup() {
    if (routeMap) { routeMap.destroy(); routeMap = null; }
    if (!state) return;
    if (!state.opened) {
      const details = h('details', { class: 'opt-details', open: Boolean(catalogPath) }, h('summary', null, 'Use an existing catalog'),
        field({ label: 'Catalog directory', input: textInput({ value: catalogPath,
          oninput: (event) => { catalogPath = event.target.value; } }),
        hint: 'Enter the path to a private catalog inside this workspace.' }));
      config.replaceChildren(card({ title: 'Optimizer catalog', subtitle: 'Open the workspace catalog to prepare inputs or attach to a run.',
        body: h('div', { class: 'opt-stack' }, h('code', { class: 'opt-path' }, state.catalog_dir), details,
          h('div', { class: 'opt-actions' }, button({ label: pending || 'Open catalog', icon: 'box', variant: 'primary',
            onclick: openCatalog, disabled: !!pending }))) }));
      return;
    }
    const edit = editing || !state.status?.id;
    const active = edit ? step : 4;
    const reachable = [true, !!draft.map, !!draft.route, !!draft.route, false];
    const navigation = stepper({ items: steps.map((label, index) => ({ id: index, label,
      disabled: !edit || !reachable[index] || !!pending || index === active })), active,
    onChange: (index) => { step = index; drawSetup(); } });
    if (!edit) {
      const prepared = preparedDraft?.revision === state.status.id ? preparedDraft : null;
      const length = trackData?.route_length_m;
      const seed = seeds.find(({ id }) => id === prepared?.seed);
      const frozen = [
        ['Map', prepared?.map.name ?? 'Prepared map'],
        ['Route', [Number.isFinite(length) ? `${fixed(length, 1)} m` : null, state.status.direction].filter(Boolean).join(' · ') || 'Unavailable'],
        ['Seed', seed?.path ?? (state.status.mode === 'seeded' ? 'Command witness' : 'None')],
        ['Revision', state.status.id.slice(0, 8)],
      ];
      config.replaceChildren(h('div', { class: 'opt-actions opt-step-head' }, navigation,
        state.status.can_create ? button({ label: 'Prepare another revision', size: 'small', disabled: !!pending,
          onclick: () => { editing = true; step = 0; drawSetup(); } }) : null),
      h('dl', { class: 'opt-frozen' }, frozen.map(([label, value]) => h('div', null,
        h('dt', { class: 'opt-label' }, label), h('dd', null, value)))));
      return;
    }
    const route = proposal.find(({ id }) => id === draft.route);
    const summaries = [
      draft.map?.name, route && `Route ${proposal.indexOf(route) + 1} · ${fixed(route.length_m, 1)} m · ${draft.direction}`,
      seeds.find(({ id }) => id === draft.seed)?.path ?? 'No seed · map-only search',
    ];
    const contents = [mapStep, routeStep, seedStep, prepareStep];
    config.replaceChildren(navigation, h('div', { class: 'opt-steps', inert: Boolean(pending) },
      ...summaries.slice(0, step).map((text, index) => h('div', { class: 'opt-summary' },
        h('div', null, h('span', { class: 'opt-label' }, steps[index]), h('strong', null, text)),
        button({ label: `Edit ${steps[index].toLowerCase()}`, variant: 'ghost', size: 'small',
          onclick: () => { step = index; drawSetup(); } }))),
      contents[step]()));
    if (pending) config.append(h('p', { class: 'secondary opt-note', role: 'status' }, pending));
  }

  function mapStep() {
    const choices = maps.filter(({ source }) => source === 'repo' || showWorkspace);
    const tiles = choices.map((map) => h('button', { type: 'button', class: 'opt-map-choice',
      'aria-pressed': draft.map?.id === map.id, onclick: () => chooseMap(map) },
    h('img', { alt: '', src: `/api/maps/${url(map.id)}/image?theme=${document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'}` }),
    h('strong', null, map.name), h('small', { class: 'secondary' },
      `${formatNumber(map.size_m[0])} × ${formatNumber(map.size_m[1])} m · ${map.source === 'repo' ? 'Repository' : 'Workspace'}`)));
    return card({ title: 'Choose a map', subtitle: 'Select a paired PGM and ROS map YAML.',
      body: h('div', { class: 'opt-stack' }, h('div', { class: 'opt-map-choices' }, tiles),
        button({ label: showWorkspace ? 'Hide workspace maps' : 'Use files from workspace',
          icon: 'map', onclick: () => { showWorkspace = !showWorkspace; drawSetup(); } }),
        showWorkspace && !maps.some(({ source }) => source === 'workspace')
          ? small(['Add a map on the ', h('a', { href: '#/maps' }, 'Maps & lines'), ' page, then refresh workspace files.']) : null,
        showWorkspace ? button({ label: 'Refresh workspace files', size: 'small', variant: 'ghost', onclick: loadFiles }) : null) });
  }

  function routeStep() {
    const { layers, markers } = routeLayers(proposal, draft.route, draft.direction);
    routeMap = mapView({ map: draft.map, layers, markers, title: 'Supported closed routes' });
    const controls = h('div', { class: 'opt-stack' },
      field({ label: 'Physical route', input: select({
        onchange: (event) => {
          draft.route = event.target.value || null;
          updateRoute();
        },
        value: draft.route ?? '',
        options: [{ value: '', label: 'Select a closed route' }, ...proposal.map((route, index) => ({
          value: route.id, label: `Route ${index + 1} · ${fixed(route.length_m, 1)} m`,
        }))],
      }) }),
      segmented({ label: 'Driving direction', options: directions, value: draft.direction, onChange: (value) => {
        draft.direction = value;
        updateRoute();
      } }),
      h('div', { class: 'opt-actions' }, button({ label: 'Continue to seed', variant: 'primary',
        disabled: !draft.route, onclick: () => { step = 2; drawSetup(); } })));
    const next = controls.querySelector('button');
    function updateRoute() {
      const layout = routeLayers(proposal, draft.route, draft.direction);
      routeMap.setLayers(layout.layers);
      routeMap.setMarkers(layout.markers);
      next.disabled = !draft.route;
    }
    return card({ title: 'Select route and direction', body: h('div', { class: 'opt-preview' }, routeMap.el, controls) });
  }

  function seedStep() {
    return card({ title: 'Choose a seed', subtitle: 'A native command-witness NPZ initializes the search. The source replay checks it against the chosen route.',
      body: h('div', { class: 'opt-stack' }, field({ label: 'Workspace command witness', input: select({
        onchange: (event) => { draft.seed = event.target.value || null; },
        value: draft.seed ?? '',
        options: [{ value: '', label: 'None · map-only search' }, ...seeds.map(({ id, path }) => ({ value: id, label: path }))],
      }) }), seeds.length ? null : small('Place an NPZ under workspace racelines/ to select it here.'),
      h('div', { class: 'opt-actions' }, button({ label: 'Continue to prepare', variant: 'primary',
        onclick: () => { step = 3; drawSetup(); } }),
      button({ label: 'Refresh workspace files', size: 'small', variant: 'ghost', onclick: loadFiles }))) });
  }

  function prepareStep() {
    return card({ title: 'Freeze this revision', body: h('div', { class: 'opt-stack' },
      small('Prepare freezes the map, route, direction and seed. Start launches the solver separately.'),
      h('div', { class: 'opt-actions' }, button({ label: 'Prepare inputs', icon: 'check', variant: 'primary',
        disabled: !state.status?.can_create || !online, onclick: prepare }),
      state.status?.id ? button({ label: 'Cancel setup', variant: 'ghost',
        onclick: () => { editing = false; drawSetup(); } }) : null)) });
  }

  const control = h('div');
  const metrics = h('div', { class: 'opt-kpis' });
  const timeline = h('ol', { class: 'opt-timeline', 'aria-label': 'Optimizer stages' });
  const gates = h('div');
  const candidates = h('div');
  const log = h('pre', { class: 'log-output opt-log', tabindex: 0, 'aria-label': 'Latest optimizer worker output' });
  const logPanel = h('details', { class: 'card opt-details' }, h('summary', null, 'Worker log'), log);
  const logNote = small('Residual is IPOPT’s internal primal infeasibility (inf_pr). Objective values use a separate scale.');
  const floorNote = h('span', { hidden: true }, ' Residuals at or below 1e-12 share the chart floor. The table shows exact values.');
  logNote.append(floorNote);
  let logScale = false, logRevision;
  const scaleToggle = button({ label: 'Log residual scale', size: 'small', onclick: () => {
    logScale = !logScale;
    floorNote.hidden = !logScale;
    scaleToggle.setAttribute('aria-pressed', String(logScale));
    drawCharts(true);
  } });
  scaleToggle.setAttribute('aria-pressed', 'false');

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
  const lap = graphicSlot(), residual = graphicSlot(), objective = graphicSlot(), previewTrack = graphicSlot();
  run.append(control, metrics, card({ title: 'Search stages', body: timeline }),
    h('div', { class: 'opt-pair' }, previewTrack.el, gates),
    lap.el, h('section', { class: 'opt-stack' },
      h('div', { class: 'opt-section-head' }, h('h2', { class: 'section-title' }, 'IPOPT convergence'), scaleToggle),
      logNote,
      h('div', { class: 'opt-pair' }, residual.el, objective.el)),
    candidates, logPanel);

  function reconcile(node, key, build) {
    if (node.dataset.key === key) return;
    node.dataset.key = key;
    node.replaceChildren(...[build()].flat());
  }

  function buildTrack(track, title, signal) {
    const { map, revision } = track;
    const layers = track.layers.map((item) => ({
      name: item.name, color: 0, width: item.kind === 'raceline' ? 3 : 1.5,
      opacity: item.kind === 'route' && track.layers.length > 1 ? 0.4 : 1,
      x: [...item.x, item.x[0]], y: [...item.y, item.y[0]],
      values: item.v && [...item.v, item.v[0]], unit: 'm/s',
    }));
    return mapView({ map, layers, title, signal,
      imageUrl: (theme) => `${base}/map/${url(revision)}/image?theme=${theme}` });
  }

  function drawCharts(force = false) {
    const status = state.status;
    const history = snapshot.history ?? [];
    const elapsed = snapshot.elapsed_s;
    const targets = practiceTargets(status);
    lap.set(JSON.stringify([status.id, history, targets, Math.floor(elapsed / 10)]), () => lineChart({
      title: 'Best verified lap over time', unit: 's', xLabel: 'Elapsed wall time (s)',
      series: [lapSeries(history, elapsed)], references: targets,
      status: history.length ? null : 'No verified source-model laps yet.',
    }), force);
    const values = snapshot.ipopt_history ?? [];
    const x = values.map(({ iteration }) => iteration);
    const chart = (title, name, key, color, yLogFloor) => lineChart({
      title, xLabel: 'Iteration', series: [{ name, x, y: values.map((point) => point[key]), color }], yLogFloor,
      status: values.length ? null : 'Waiting for IPOPT iteration output.',
    });
    const dataKey = JSON.stringify([status.id, values]);
    residual.set(dataKey + logScale, () => chart('Primal infeasibility', 'inf_pr', 'primal_infeasibility', 0,
      logScale ? 1e-12 : undefined), force);
    objective.set(dataKey, () => chart('Objective', 'Objective', 'objective', 1), force);
  }

  async function showCandidate(candidate) {
    try {
      const track = await api.get(base + '/track?export=' + url(candidate.id), { signal });
      if (signal.aborted) return;
      const map = buildTrack(track, 'Candidate speed', signal);
      const popup = modal({ title: `Candidate ${candidate.id}`, body: map.el, onClose: () => {
        map.destroy();
        popup.remove();
      } });
      popup.classList.add('opt-map-dialog');
      root.append(popup);
      popup.showModal();
    } catch (error) {
      if (!signal.aborted) toast(error.message, 'bad');
    }
  }

  function candidateRows() {
    return table({ rows: exports, empty: small('Verified exports appear here after independent source replay.'),
      sort: { key: 'lap_s', direction: 'asc' }, columns: [
        { key: 'id', label: 'Candidate', render: (id) => h('code', null, id) },
        { key: 'lap_s', label: 'Source lap (s)', numeric: true, render: (value) => fixed(value) },
        { key: 'reserve_m', label: 'Reserve (mm)', numeric: true, render: (value) => fixed(value * 1000, 2) },
        { key: 'size', label: 'Size (KiB)', numeric: true, render: (value) => formatNumber(value / 1024) },
        { key: 'sha256', label: 'SHA-256', render: (sha) => h('code', { title: sha }, sha.slice(0, 12)) },
        { key: 'actions', label: 'Actions', sortable: false, render: (_, item) => {
          const endpoint = `/exports/${url(item.id)}`;
          const copied = promoted.get(item.id) ?? item.raceline_id;
          return h('div', { class: 'opt-row-actions' },
            button({ label: 'Preview on map', size: 'small', onclick: () => showCandidate(item) }),
            link('Download CSV', base + endpoint + '/download'),
            button({ label: copied ? 'Copied to candidates' : 'Copy to candidates', size: 'small',
              disabled: Boolean(pending || copied), onclick: () => change(endpoint + '/promote', { as: 'candidate' },
                'Copying candidate…', (result) => {
                  promoted.set(item.id, result.id);
                  toast('Raceline copied to workspace candidates.');
                }) }),
            copied ? link('Use in simulator', `#/sim?raceline=${url(copied)}`)
              : button({ label: 'Use in simulator', size: 'small', disabled: true }));
        } },
      ] });
  }

  function drawRun() {
    const status = state?.status;
    run.hidden = !status?.id;
    if (run.hidden) return;
    const phase = phases[status.phase] ?? ['Unavailable', 'warn'];
    const action = status.actions[0];
    const canRun = state.capable.casadi && state.capable.native_kernel;
    const message = status.phase === 'pausing' ? 'The worker is pausing at a checkpoint.'
      : (outcomes[status.outcome] ?? stageMessages[status.stage] ?? stages[status.stage]);
    reconcile(control, JSON.stringify([status.id, phase, message, action, pending, online, canRun]), () => card({
      title: 'Run',
      actions: h('div', { class: 'opt-actions' }, badge(...phase),
        action ? button({ label: labelAction(action), icon: action === 'pause' ? 'stop' : 'play',
          variant: 'primary', disabled: !online || Boolean(pending) || (action !== 'pause' && !canRun),
          onclick: action === 'start' ? confirmStart : () => act(action) }) : null),
      body: h('div', { class: 'opt-stack' }, small(message),
        small('The detached worker continues when the browser closes. A work limit leaves optimality unproven.'),
        action && action !== 'pause' ? h('details', { class: 'opt-details' }, h('summary', null, 'Worker command'),
          h('code', { class: 'opt-path' }, workerCommand()),
          small('Runs in the private revision directory with Python and dynamic-library overrides cleared.')) : null),
    }));
    const elapsed = snapshot.elapsed_s;
    const stage = stages[status.stage];
    reconcile(metrics, JSON.stringify([status.best_lap_s, status.best_reserve_m, Math.floor(elapsed), stage]), () => [
      kpi({ label: 'Best verified source-model lap', value: fixed(status.best_lap_s), unit: 's' }),
      kpi({ label: 'Reserve above the 50 mm gate', value: fixed(status.best_reserve_m == null ? null : status.best_reserve_m * 1000, 2), unit: 'mm' }),
      kpi({ label: 'Elapsed wall time', value: Number.isFinite(elapsed) ? formatNumber(Math.floor(elapsed), 0) : '—', unit: 's' }),
      kpi({ label: 'Stage', value: stage ?? '—' }),
    ]);
    const sequence = [...new Set(['input_ready', ...(status.phase !== 'ready' ? ['starting'] : []),
      ...(snapshot.stages ?? []), status.stage])].filter((key) => stages[key]);
    reconcile(timeline, JSON.stringify([sequence, status.stage, status.phase]), () => sequence.map((key) => {
      const current = key === status.stage;
      return h('li', { class: 'opt-stage', 'aria-current': current ? 'step' : null,
        dataset: { state: current ? (status.phase === 'failed' ? 'failed' : 'active') : 'done' } },
      h('span', { class: 'opt-stage-dot', 'aria-hidden': 'true' }), stages[key]);
    }));
    const acceptance = snapshot.acceptance;
    reconcile(gates, JSON.stringify(acceptance ?? null), () => card({ title: 'Best candidate acceptance',
      body: acceptance ? [small(acceptance.summary), checklist(acceptance.gates.map((gate) => {
        const scale = gate.unit === 'm' ? 1000 : 1;
        const unit = gate.unit === 'm' ? ' mm' : '';
        const value = Number.isFinite(gate.value) ? `${Number((gate.value * scale).toPrecision(6))}${unit}` : null;
        const limit = Number.isFinite(gate.limit) ? `${gate.comparison} ${gate.limit * scale}${unit}` : null;
        return { label: gate.label, status: { passed: 'ok', failed: 'fail', pending: 'warn' }[gate.status],
          detail: [value, limit].filter(Boolean).join(' · ') || gate.detail };
      }))] : small('Acceptance checks appear with the first verified candidate.') }));
    if (trackData?.map) {
      previewTrack.set(JSON.stringify([trackData.revision, snapshot.best_id]), () =>
        buildTrack(trackData, snapshot.best_id ? 'Best source-certified raceline' : 'Prepared route'), true);
    }
    const candidateKey = JSON.stringify([exports, [...promoted], pending]);
    reconcile(candidates, candidateKey, () => card({ title: 'Verified exports', body: candidateRows() }));
    if (['running', 'pausing'].includes(status.phase) && logRevision !== status.id) {
      logPanel.open = true;
      logRevision = status.id;
    }
    const tail = snapshot.log_lines?.join('\n') ?? '';
    const rendered = tail ? ansiStripper()(tail) : 'Worker output appears after Start.';
    if (log.textContent !== rendered) {
      const following = log.scrollHeight - log.clientHeight - log.scrollTop < 16;
      log.textContent = rendered;
      if (following) log.scrollTop = log.scrollHeight;
    }
    drawCharts();
  }

  async function loadFiles() {
    try {
      const [mapFiles, seedFiles] = await Promise.all([
        api.get('/api/maps', { signal }), api.get(base + '/seeds', { signal }),
      ]);
      if (signal.aborted) return;
      maps = mapFiles.maps;
      seeds = seedFiles.seeds;
      drawSetup();
    } catch (error) {
      if (!signal.aborted) tell(setupError, error.message);
    }
  }

  refresh(true);
  loadFiles();
  return { el: root, destroy() {
    clearTimeout(interval);
    routeMap?.destroy();
    for (const chart of [lap, residual, objective, previewTrack]) chart.destroy();
  } };
}
