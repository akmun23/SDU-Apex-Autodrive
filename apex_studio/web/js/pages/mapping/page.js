import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { trackReady } from '../../core/store.js';
import { toast } from '../../core/toast.js';
import { mapImageUrl } from '../../map/mapview.js';
import { badge, button, card, checklist, skeleton } from '../../ui/primitives.js';
import { field, textInput } from '../../ui/form.js';
import { facts } from '../runs/common.js';
import { clock } from '../sim/model.js';
import { STAGES, TONES, importBody, mapName, progressFacts, startBlock, startBody } from './model.js';

const LOGS = [['runtime', 'Mapper'], ['simulator', 'Simulator'], ['runner', 'Runner']];

export default function mapping({ signal, setTitle }) {
  setTitle('Mapping');
  const form = { track: 'icra', runId: '' };
  const state = { options: null, live: { active: false, job_id: null } };
  let confirmedClockwise = false;
  let pollTimer, starting = false, importing = false, importName = '', sideKey = '', configKey = '';
  const configHost = h('div', null, skeleton({ lines: 6, label: 'Loading mapping options' }));
  const sideHost = h('div', { class: 'sim-side' }, skeleton({ lines: 6, label: 'Checking the host' }));
  const root = h('div', { class: 'sim-page' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Mapping'),
      h('p', { class: 'secondary' }, 'Drive one slow lap with Follow the Gap while SLAM builds an occupancy grid of a simulator track. '
        + 'Then add the tidied grid to Maps & lines to optimize racelines on it.')),
    h('div', { class: 'sim-layout' }, configHost, sideHost));

  const preflight = () => state.options?.tracks.find(({ id }) => id === form.track)?.preflight;
  const active = () => state.live.active || starting;

  async function loadOptions(refresh = false) {
    try {
      state.options = await api.get(`/api/mapping/options${refresh ? '?refresh=1' : ''}`, { signal });
    } catch (error) {
      if (!signal.aborted) configHost.replaceChildren(card({ title: 'Mapping unavailable', body: h('p', { class: 'secondary' }, error.message) }));
      return;
    }
    if (signal.aborted) return;
    renderConfig(true);
    renderSide(true);
  }

  function renderConfig(force = false) {
    const blocked = startBlock({ preflight: preflight(), active: active() });
    // Redrawing would take the focus from the run name while the page polls.
    const key = JSON.stringify([form.track, blocked]);
    if (!force && key === configKey) return;
    configKey = key;
    const tracks = state.options.tracks.map((track) => h('button', { type: 'button', class: 'filter-pill',
      'aria-pressed': String(track.id === form.track), onclick: () => { form.track = track.id; renderConfig(); renderSide(true); } }, track.label));
    const start = button({ label: 'Start mapping', icon: 'play', variant: 'primary', disabled: Boolean(blocked), onclick: startRun });
    configHost.replaceChildren(card({
      title: 'Configuration',
      body: h('div', { class: 'sim-form' },
        h('div', { class: 'sim-section' }, h('span', { class: 'field-label' }, 'Simulator track'),
          h('div', { class: 'filter-pills', role: 'group', 'aria-label': 'Track' }, tracks)),
        field({ label: 'Run name', hint: 'Letters, digits, hyphens and underscores.', input: textInput({
          placeholder: `${form.track}-YYYYMMDD-HHMMSS`, maxlength: 64, 'aria-label': 'Run name', value: form.runId,
          oninput: (event) => { form.runId = event.target.value; } }) }),
        h('p', { class: 'secondary sim-hint' }, 'The run builds the mapping image, starts the track\'s simulator in batchmode and stops it when the lap is done. '
          + 'The grid stays in the run folder until you add it.'),
        h('div', { class: 'sim-start' }, start, h('p', { class: 'sim-block', role: 'status', dataset: { state: blocked ? 'blocked' : 'ready' } }, blocked ?? ''))),
    }));
    configHost.firstChild.inert = active();
  }

  async function startRun() {
    starting = true;
    renderConfig(true);
    try {
      const { run_id: runId } = await api.post('/api/mapping/start', startBody(form));
      if (signal.aborted) return;
      importName = '';
      confirmedClockwise = false;
      toast(`Mapping run ${runId} started.`);
    } catch (error) {
      if (signal.aborted) return;
      toast(error.message, 'bad');
      loadOptions(true);
    } finally {
      starting = false;
    }
    await poll();
  }

  async function stopRun(jobId) {
    await api.post(`/api/jobs/${encodeURIComponent(jobId)}/stop`, {});
    toast('Stop requested.');
    await poll();
  }

  async function addMap(live) {
    importing = true;
    renderSide(true);
    try {
      const { map } = await api.post('/api/mapping/import', importBody(live, importName || mapName(live.run_id), confirmedClockwise));
      if (signal.aborted) return;
      toast(`Map ${map.name} added.`);
      state.live = await api.get('/api/mapping/live', { signal });
    } catch (error) {
      if (!signal.aborted) toast(error.message, 'bad');
    } finally {
      importing = false;
    }
    renderSide(true);
  }

  function resultBody(live) {
    if (live.stage === 'failed') {
      return h('p', { class: 'sim-block', dataset: { state: 'blocked' } }, live.text || 'The run ended before it finished.');
    }
    if (live.imported) {
      const ident = `workspace-${live.imported}`;
      return h('div', { class: 'sim-result-actions' },
        h('img', { class: 'maps-thumb', alt: 'Added map', src: mapImageUrl(ident, document.documentElement.dataset.theme === 'light' ? 'light' : 'dark') }),
        h('a', { class: 'table-link', href: `#/maps/${encodeURIComponent(ident)}` }, `Added as ${live.imported}`));
    }
    const name = textInput({ value: importName || mapName(live.run_id), maxlength: 48, 'aria-label': 'Map name',
      oninput: (event) => { importName = event.target.value; } });
    return h('div', { class: 'sim-form' },
      h('p', { class: 'secondary' }, 'The grid is tidied first: isolated specks are absorbed and unknown cells stay out of free space.'),
      field({ label: 'Map name', hint: 'Letters, digits, dashes and underscores.', input: name }),
      h('label', null, h('input', { type: 'checkbox', checked: confirmedClockwise,
        onchange: (event) => { confirmedClockwise = event.target.checked; } }), ' This track is driven clockwise'),
      button({ label: 'Add to Maps & lines', icon: 'plus', variant: 'primary', loading: importing, onclick: () => addMap(live) }));
  }

  function renderSide(force = false) {
    const { live, options } = state;
    // A finished run has inputs; redraw it only when something changed, not on every poll.
    const key = live.active || force ? null : JSON.stringify([live.job_id, live.stage, live.imported, importing, Boolean(options)]);
    if (key !== null && key === sideKey) return;
    sideKey = key ?? '';
    if (live.job_id) {
      sideHost.replaceChildren(card({
        title: live.active ? 'Live run' : 'Mapping result', subtitle: live.run_id,
        actions: live.active ? button({ label: 'Stop', variant: 'danger', size: 'small', onclick: () => stopRun(live.job_id) }) : null,
        body: h('div', { class: 'sim-form' },
          h('div', { class: 'sim-result-head' }, badge(STAGES[live.stage] ?? live.stage, TONES[live.stage] ?? 'neutral'),
            h('span', { class: 'mono' }, clock(live.elapsed_s))),
          facts(progressFacts(live.progress)),
          live.stage === 'done' ? resultBody(live) : live.stage === 'failed' ? resultBody(live) : null,
          h('details', { class: 'sim-plan' }, h('summary', null, 'Logs'),
            LOGS.map(([key, label]) => h('div', null, h('h3', { class: 'sim-subhead' }, label),
              h('pre', { class: 'sim-plan-text mono' }, live.tails[key] || '—'))))),
      }));
      return;
    }
    if (!options) return;
    sideHost.replaceChildren(card({
      title: 'Pre-flight', subtitle: 'Checked before every run. Nothing is changed on this machine.',
      actions: button({ label: 'Re-check', icon: 'refresh', size: 'small', onclick: () => loadOptions(true) }),
      body: checklist(preflight().checks),
    }));
  }

  async function poll() {
    clearTimeout(pollTimer);
    const was = state.live.active;
    try {
      state.live = await api.get('/api/mapping/live', { signal });
    } catch {
      if (signal.aborted) return;
    }
    if (signal.aborted) return;
    renderSide();
    if (state.options) renderConfig();
    if (was && !state.live.active) loadOptions(true);
    pollTimer = setTimeout(poll, state.live.active ? 2000 : 5000);
  }

  signal.addEventListener('abort', () => clearTimeout(pollTimer));
  trackReady(signal, Promise.all([loadOptions(), poll()]));
  return root;
}
