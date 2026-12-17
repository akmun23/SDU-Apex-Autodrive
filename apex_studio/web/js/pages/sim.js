import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { ansiStripper } from '../core/format.js';
import { icon } from '../core/icons.js';
import { trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { checklist } from '../ui/checklist.js';
import { field, number, select, switch as toggle, textInput } from '../ui/form.js';
import { modal } from '../ui/modal.js';
import { skeleton } from '../ui/skeleton.js';
import { tabs } from '../ui/tabs.js';
import { delta, deltaTone, fixed, link, outcomeBadge, runHref } from './runs/common.js';
import { LAPS, LOGS, PRESETS, clock, lapChips, outline, planText, racelineOptions, requestBody, startBlock, trackRacelines } from './sim-model.js';

const DISMISSED = 'apex-sim-dismissed';
const stateLabels = { preparing: 'Preparing', building: 'Building', starting: 'Starting', driving: 'Driving',
  finishing: 'Finishing', done: 'Complete', failed: 'Failed', stopped: 'Stopped' };
const stateTones = { preparing: 'info', building: 'info', starting: 'info', driving: 'info', finishing: 'info',
  done: 'ok', failed: 'bad', stopped: 'warn' };
const analysisText = { queued: 'Analysis queued…', running: 'Analysis running…', succeeded: 'Analysis ready.',
  failed: 'Analysis failed — see the run logs.', stopped: 'Analysis stopped.' };

function stageList() {
  const items = new Map();
  const list = h('ol', { class: 'sim-stages', 'aria-label': 'Trial stages' });
  return {
    el: list,
    update(stages) {
      for (const { id, label, state } of stages) {
        if (!items.has(id)) {
          const mark = h('span', { class: 'sim-stage-mark', 'aria-hidden': 'true' });
          const item = h('li', { class: 'sim-stage' }, mark, h('span', null, label), h('span', { class: 'sr-only' }));
          items.set(id, { item, mark, spoken: item.lastChild });
          list.append(item);
        }
        const { item, mark, spoken } = items.get(id);
        item.dataset.state = state;
        mark.replaceChildren(state === 'done' ? icon('check', 13) : state === 'failed' ? icon('close', 13) : '');
        spoken.textContent = ` ${state}`;
      }
    },
  };
}

function liveSession({ reference, root, onDismiss, onStop }) {
  let current = null, base = 0, baseAt = 0, logName = 'watcher', ticker;
  const stages = stageList();
  const title = h('h2', { class: 'section-title' }, 'Live session');
  const runLabel = h('span', { class: 'mono sim-run-id' });
  const pill = h('span');
  const timer = h('span', { class: 'sim-clock mono', 'aria-label': 'Elapsed time' });
  const stop = button({ label: 'Stop', icon: 'stop', variant: 'danger', size: 'small', onclick: () => confirmStop() });
  const lapCount = h('span', { class: 'sim-lap-count' });
  const lapTotal = h('span', { class: 'secondary' });
  const chips = h('ul', { class: 'sim-laps', 'aria-label': 'Completed laps' });
  const result = h('div', { class: 'sim-result', hidden: true });
  const output = h('pre', { class: 'log-output sim-log', tabindex: 0, 'aria-label': 'Trial log output' });
  const logTabs = tabs({ items: LOGS.map(([id, label]) => ({ id, label })), active: logName,
    onChange: (id) => { logName = id; showLog(true); } });
  const el = h('section', { class: 'card sim-session', 'aria-label': 'Live session' },
    h('header', { class: 'sim-session-head' }, h('div', null, title, runLabel), h('div', { class: 'sim-session-meta' }, pill, timer, stop)),
    stages.el,
    h('div', { class: 'sim-progress' }, h('div', { class: 'sim-counter', role: 'status' }, lapCount, lapTotal), chips),
    result,
    h('div', { class: 'sim-logs' }, logTabs, output));

  function confirmStop() {
    const feedback = h('p', { class: 'dialog-error', role: 'alert', hidden: true });
    const cancel = button({ label: 'Keep running', onclick: () => dialog.close() });
    const submit = button({ label: 'Stop trial', icon: 'stop', variant: 'danger', onclick: async () => {
      submit.disabled = cancel.disabled = true;
      try {
        await onStop(current.job_id);
        dialog.close();
      } catch (error) {
        feedback.textContent = error.message;
        feedback.hidden = false;
        submit.disabled = cancel.disabled = false;
      }
    } });
    const dialog = modal({ title: 'Stop this trial?', body: [h('p', null,
      'The controller, simulator and recorder containers are stopped. The partial recording is kept in Runs.'), feedback],
    actions: [cancel, submit], onClose: (event) => event.currentTarget.remove() });
    root.append(dialog);
    dialog.showModal();
  }

  function showLog(jump = false) {
    const text = ansiStripper()(current?.tails?.[logName] ?? '').trimEnd() || 'No output yet.';
    const pinned = jump || output.scrollHeight - output.clientHeight - output.scrollTop < 8;
    if (output.textContent !== text) output.textContent = text;
    if (pinned) output.scrollTop = output.scrollHeight;
  }

  function showResult(live) {
    const stopped = live.state === 'stopped';
    const analysis = live.analysis ? analysisText[live.analysis.state] : null;
    const reason = live.outcome?.text && live.outcome.kind !== 'complete' ? live.outcome.text : '';
    result.replaceChildren(
      h('div', { class: 'sim-result-head' }, stopped || live.state === 'done' ? null : outcomeBadge(live.outcome?.kind ?? 'incomplete'),
        h('span', null, stopped ? 'The trial was stopped; the partial recording is kept.'
          : live.state === 'done' ? 'The trial reached its lap limit.' : reason || 'The trial ended before it finished.')),
      analysis ? h('p', { class: 'sim-analysis', 'data-state': live.analysis.state },
        live.analysis.state === 'running' || live.analysis.state === 'queued' ? h('span', { class: 'sim-spinner', 'aria-hidden': 'true' }) : null,
        analysis) : h('p', { class: 'secondary' }, 'The final lap time and all telemetry appear in the run report.'),
      h('div', { class: 'sim-result-actions' }, link('Open run', runHref(live.run_id), 'primary'),
        button({ label: 'Start another', onclick: onDismiss })));
    result.hidden = false;
  }

  function tick() {
    if (current?.active) timer.textContent = clock(base + (performance.now() - baseAt) / 1000);
  }

  return {
    el, jobId: () => current?.job_id,
    update(live) {
      current = live;
      base = live.elapsed_s;
      baseAt = performance.now();
      clearInterval(ticker);
      ticker = live.active ? setInterval(tick, 1000) : null;
      runLabel.textContent = live.run_id;
      pill.replaceChildren(badge(stateLabels[live.state] ?? live.state, stateTones[live.state] ?? 'neutral'));
      timer.textContent = clock(live.elapsed_s);
      stop.hidden = !live.active;
      title.textContent = live.active ? 'Live session' : 'Trial result';
      stages.update(live.stages);
      lapCount.textContent = live.lap_count ?? 0;
      lapTotal.textContent = ` of ${live.target_laps} laps`;
      chips.replaceChildren(...lapChips(live.laps, reference()).map((lap) => h('li', { class: 'sim-lap',
        dataset: { warmup: lap.warmup, best: lap.best } },
      h('strong', null, `Lap ${lap.lap}`), h('span', { class: 'mono' }, `${fixed(lap.time)} s`),
      lap.warmup ? h('small', null, 'warm-up') : lap.delta == null ? null : h('small', { class: 'mono', dataset: { tone: deltaTone(lap.delta) } },
        `${delta(lap.delta)} s`))));
      if (live.active) result.hidden = true;
      else showResult(live);
      showLog();
    },
    destroy: () => clearInterval(ticker),
  };
}

export default function sim({ query, signal, setTitle }) {
  setTitle('Simulator');
  const form = { track: 'practice', laps: 6, raceline: '', overlay: '', runId: '', timeout: 240, native: false, lto: false,
    horizon: 30, isolation: true, sensorDelay: 0, sensorAge: 0, actuatorDelay: 0 };
  const state = { options: null, live: { active: false, job_id: null }, planError: '', dismissed: sessionStorage.getItem(DISMISSED) };
  let optionsToken = 0, planToken = 0, planTimer, pollTimer, session, config = null, starting = false;
  const configHost = h('div', null, skeleton({ lines: 8, label: 'Loading trial options' }));
  const sideHost = h('div', { class: 'sim-side' }, skeleton({ lines: 6, label: 'Checking the host' }));
  const root = h('div', { class: 'sim-page' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Simulator'),
      h('p', { class: 'secondary' }, 'Run the controller against Unity in batchmode. The trial drives itself, records a bag and opens in Runs.')),
    h('p', { class: 'sim-banner' }, icon('power', 16),
      h('span', null, 'The simulator always runs in batchmode (no graphics). Trials require the ', h('code', null, 'performance'), ' power profile.')),
    h('div', { class: 'sim-layout' }, configHost, sideHost));

  const reference = () => state.options?.tracks.find(({ id }) => id === form.track)?.reference_lap_s ?? null;

  async function loadOptions(refresh = false) {
    const token = ++optionsToken;
    try {
      const options = await api.get(`/api/sim/options?track=${form.track}${refresh ? '&refresh=1' : ''}`, { signal });
      if (token !== optionsToken || signal.aborted) return;
      const first = !state.options;
      state.options = options;
      if (first) {
        const wanted = options.racelines.find(({ id }) => id === query.get('raceline'));
        if (wanted?.map_id && wanted.map_id !== form.track && options.tracks.some(({ id }) => id === wanted.map_id)) {
          form.track = wanted.map_id;
          form.raceline = wanted.id;
          return loadOptions();
        }
        if (wanted) form.raceline = wanted.id;
        if (options.overlays.some(({ id }) => id === query.get('overlay'))) form.overlay = query.get('overlay');
      }
      if (!trackRacelines(options, form.track).some(({ id }) => id === form.raceline)) {
        form.raceline = options.racelines.find(({ id }) => id === form.track)?.id ?? '';
      }
      if (!config) {
        config = buildConfig();
        configHost.replaceChildren(config.el);
      }
      config.refresh();
      renderSide();
      schedulePlan();
    } catch (error) {
      if (token === optionsToken && !signal.aborted) {
        configHost.replaceChildren(card({ title: 'Simulator unavailable', body: h('p', { class: 'secondary' }, error.message) }));
      }
    }
  }

  function schedulePlan() {
    clearTimeout(planTimer);
    planTimer = setTimeout(async () => {
      const token = ++planToken;
      try {
        const plan = await api.post('/api/sim/plan', requestBody(form));
        if (token !== planToken || signal.aborted) return;
        state.planError = '';
        config?.showPlan(plan);
      } catch (error) {
        if (token !== planToken || signal.aborted) return;
        state.planError = error.message;
        config?.showPlan(null);
      }
      config?.syncStart();
    }, 200);
  }

  function update(change) {
    Object.assign(form, change);
    config?.syncStart();
    schedulePlan();
  }

  function buildConfig() {
    const tiles = state.options.tracks.map((track) => {
      const shape = h('div', { class: 'sim-shape', 'aria-hidden': 'true' });
      api.get(`/api/racelines/${encodeURIComponent(track.reference_id)}`, { signal }).then(({ x, y }) => {
        const { box, points } = outline(x, y);
        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('viewBox', box);
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
        line.setAttribute('points', points);
        svg.append(line);
        shape.replaceChildren(svg);
      }, () => {});
      return h('button', {
        type: 'button', class: 'sim-track', role: 'radio', dataset: { track: track.id }, onclick: () => {
          if (form.track === track.id) return;
          form.track = track.id;
          form.raceline = '';
          loadOptions();
        },
      }, shape, h('span', { class: 'sim-track-copy' }, h('strong', null, track.label),
        h('small', null, Number.isFinite(track.reference_lap_s) ? `Reference ${fixed(track.reference_lap_s)} s` : 'No reference lap')));
    });
    const lapsInput = number({ min: LAPS.min, max: LAPS.max, step: 1, value: form.laps, 'aria-label': 'Laps',
      oninput: (event) => { update({ laps: event.target.valueAsNumber }); syncLaps(); } });
    const bump = (by) => () => {
      const next = Math.min(LAPS.max, Math.max(LAPS.min, (Number.isFinite(form.laps) ? form.laps : LAPS.min) + by));
      lapsInput.value = next;
      update({ laps: next });
      syncLaps();
    };
    const presets = PRESETS.map(([name, laps]) => h('button', { type: 'button', class: 'filter-pill', onclick: () => {
      lapsInput.value = laps;
      update({ laps });
      syncLaps();
    } }, `${name} · ${laps}`));
    const lapsNote = h('p', { class: 'secondary sim-hint' });
    const racelineSelect = h('div');
    const overlaySelect = h('div');
    const plan = h('pre', { class: 'sim-plan-text mono' });
    const planNotes = h('div', { class: 'sim-plan-notes' });
    const reason = h('p', { class: 'sim-block', role: 'status' });
    const start = button({ label: 'Start batch trial', icon: 'play', variant: 'primary', onclick: () => startTrial() });
    const latencyWarning = h('p', { class: 'sim-warning', hidden: true }, icon('warning', 15),
      'Injected delays make this run incomparable with standard runs.');
    const syncLatency = () => { latencyWarning.hidden = ![form.sensorDelay, form.sensorAge, form.actuatorDelay].some((value) => value > 0); };
    const numeric = (label, key, extra, hint) => field({ label, hint, input: number({ ...extra, value: form[key],
      oninput: (event) => { update({ [key]: event.target.valueAsNumber }); syncLatency(); } }) });

    function syncLaps() {
      PRESETS.forEach(([, laps], index) => presets[index].setAttribute('aria-pressed', String(form.laps === laps)));
      lapsNote.textContent = Number.isInteger(form.laps) && form.laps >= LAPS.min
        ? `Lap 1 is the warm-up lap, so ${form.laps - 1} ${form.laps === 2 ? 'lap is' : 'laps are'} scored.` : `Choose ${LAPS.min} to ${LAPS.max} laps.`;
    }
    const el = card({
      title: 'Configuration',
      body: h('div', { class: 'sim-form' },
        h('div', { class: 'sim-section' }, h('span', { class: 'field-label' }, 'Track'),
          h('div', { class: 'sim-tracks', role: 'radiogroup', 'aria-label': 'Track' }, tiles)),
        h('div', { class: 'sim-section' }, h('span', { class: 'field-label' }, 'Laps'),
          h('div', { class: 'sim-laps-row' }, button({ label: 'Fewer laps', icon: 'minus', size: 'icon', variant: 'secondary', onclick: bump(-1) }),
            lapsInput, button({ label: 'More laps', icon: 'plus', size: 'icon', variant: 'secondary', onclick: bump(1) }),
            h('div', { class: 'filter-pills' }, presets)), lapsNote),
        h('div', { class: 'sim-section sim-pair' },
          field({ label: 'Raceline', input: racelineSelect, hint: 'Defaults to the track reference.' }),
          field({ label: 'MPC overlay', input: overlaySelect, hint: h('span', null, 'Overrides for this run only. ', h('a', { class: 'table-link', href: '#/params' }, 'Edit parameters')) })),
        field({ label: 'Run name', hint: 'Letters, digits, hyphens and underscores.', input: textInput({
          placeholder: `${form.track}-YYYYMMDD-HHMMSS`, maxlength: 64, 'aria-label': 'Run name',
          oninput: (event) => update({ runId: event.target.value }) }) }),
        h('details', { class: 'sim-advanced' }, h('summary', null, 'Advanced'),
          h('div', { class: 'sim-grid' },
            numeric('Wall timeout (s)', 'timeout', { min: 60, max: 3600, step: 10 }, 'Supervisor limit for the whole trial.'),
            numeric('Horizon (25 ms stages)', 'horizon', { min: 10, max: 80, step: 1 }, 'Compile-time MPC horizon.'),
            toggle({ label: 'Native CPU tuning', checked: form.native, onChange: (native) => update({ native }) }),
            toggle({ label: 'Link-time optimization', checked: form.lto, onChange: (lto) => update({ lto }) }),
            toggle({ label: 'CPU isolation', checked: form.isolation, onChange: (isolation) => update({ isolation }) })),
          h('h3', { class: 'sim-subhead' }, 'Development latency injection'),
          h('div', { class: 'sim-grid' },
            numeric('Sensor delay (ms)', 'sensorDelay', { min: 0, max: 75, step: 0.5 }),
            numeric('Sensor minimum age (ms)', 'sensorAge', { min: 0, max: 75, step: 0.5 }, 'Use either delay or minimum age.'),
            numeric('Actuator delay (ms)', 'actuatorDelay', { min: 0, max: 75, step: 0.5 })), latencyWarning),
        h('details', { class: 'sim-plan' }, h('summary', null, 'Plan — exact command and environment'), plan, planNotes),
        h('div', { class: 'sim-start' }, start, reason)),
    });

    return {
      el,
      refresh() {
        tiles.forEach((tile) => tile.setAttribute('aria-checked', String(tile.dataset.track === form.track)));
        const lines = racelineOptions(state.options, form.track, form.raceline);
        racelineSelect.replaceChildren(select({ options: lines, value: form.raceline, 'aria-label': 'Raceline',
          onchange: (event) => update({ raceline: event.target.value }) }));
        overlaySelect.replaceChildren(select({ value: form.overlay, 'aria-label': 'MPC overlay',
          options: [{ value: '', label: 'None — track defaults' }, ...state.options.overlays.map((item) => ({
            value: item.id, label: `${item.name} · ${item.keys.length} parameters` }))],
        onchange: (event) => update({ overlay: event.target.value }) }));
        el.querySelector('input[aria-label="Run name"]').placeholder = `${form.track}-YYYYMMDD-HHMMSS`;
        syncLaps();
        syncLatency();
        this.syncStart();
      },
      showPlan(next) {
        plan.textContent = next ? planText(next) : state.planError;
        planNotes.replaceChildren(...(next?.inputs ?? []).map(({ from, to }) => h('p', { class: 'secondary' }, `Copies ${from} to ${to}`)),
          ...(next?.warnings ?? []).map((text) => h('p', { class: 'sim-warning' }, icon('warning', 15), text)));
      },
      syncStart() {
        const busy = state.live.active || starting;
        el.inert = busy;
        const blocked = startBlock({ preflight: state.options?.preflight, planError: state.planError, active: busy });
        start.disabled = Boolean(blocked);
        reason.textContent = blocked ?? '';
        reason.dataset.state = blocked ? 'blocked' : 'ready';
      },
    };
  }

  async function startTrial() {
    starting = true;
    config.syncStart();
    try {
      const { run_id: runId } = await api.post('/api/sim/start', requestBody(form));
      if (signal.aborted) return;
      sessionStorage.removeItem(DISMISSED);
      state.dismissed = null;
      toast(`Trial ${runId} started.`);
    } catch (error) {
      if (signal.aborted) return;
      toast(error.message, 'bad');
      loadOptions(true);
    } finally {
      starting = false;
    }
    await poll();
  }

  async function stopTrial(jobId) {
    await api.post(`/api/jobs/${encodeURIComponent(jobId)}/stop`, {});
    toast('Stop requested.');
    await poll();
  }

  function dismiss() {
    state.dismissed = state.live.job_id;
    sessionStorage.setItem(DISMISSED, state.dismissed);
    renderSide();
    loadOptions(true);
  }

  function renderSide() {
    const { live, options } = state;
    if (live.job_id && (live.active || live.job_id !== state.dismissed)) {
      if (session?.jobId() !== live.job_id) {
        session?.destroy();
        session = liveSession({ reference, root, onDismiss: dismiss, onStop: stopTrial });
        sideHost.replaceChildren(session.el);
      }
      session.update(live);
      return;
    }
    session?.destroy();
    session = null;
    if (!options) return;
    sideHost.replaceChildren(card({
      title: 'Pre-flight', subtitle: 'Checked before every trial. Nothing is changed on this machine.',
      actions: button({ label: 'Re-check', icon: 'refresh', size: 'small', onclick: () => loadOptions(true) }),
      body: checklist(options.preflight.checks),
    }));
  }

  async function poll() {
    clearTimeout(pollTimer);
    const was = state.live.active;
    try {
      state.live = await api.get('/api/sim/live', { signal });
    } catch {
      if (signal.aborted) return;
    }
    if (signal.aborted) return;
    renderSide();
    config?.syncStart();
    if (was && !state.live.active) loadOptions(true);
    const busy = state.live.active || ['queued', 'running'].includes(state.live.analysis?.state);
    pollTimer = setTimeout(poll, busy ? 1500 : 5000);
  }

  signal.addEventListener('abort', () => {
    clearTimeout(planTimer);
    clearTimeout(pollTimer);
    session?.destroy();
  });
  trackReady(signal, Promise.all([loadOptions(), poll()]));
  return root;
}
