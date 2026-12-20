import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { dateTime } from '../../core/format.js';
import { jobsState, trackReady } from '../../core/store.js';
import { toast } from '../../core/toast.js';
import { badge, button, modal } from '../../ui/primitives.js';
import { logview } from '../../ui/logview.js';
import { tabs } from '../../ui/tabs.js';
import { driving, solver } from './analysis.js';
import { link, loadInto, outcomeBadge, runApi, runHref, short, trackName, withUnit } from './common.js';
import { bagTab, logs } from './inspect.js';
import { overview } from './overview.js';
import { trajectory } from './trajectory.js';

const views = { overview, driving, solver, trajectory, bag: bagTab, logs };
let focusTab;
const tabLabels = { trajectory: 'Replay', bag: 'Recording' };
const items = Object.keys(views).map((id) => ({
  id, label: tabLabels[id] ?? id[0].toUpperCase() + id.slice(1), controls: 'run-panel',
}));

function analyzeDialog(run, signal, refresh) {
  const confirm = button({ label: 'Start analysis', variant: 'primary', disabled: true, onclick: start });
  const close = button({ label: 'Close', onclick: () => dialog.close() });
  const body = h('div', { class: 'run-stack' });
  const actions = h('div', { class: 'run-actions' }, close, confirm);
  let live;
  const scope = new AbortController();
  const dialog = modal({ title: `Analyze ${run.id}`, body, actions, onClose: () => {
    scope.abort(); live?.destroy(); dialog.remove();
  } });
  signal.addEventListener('abort', () => dialog.close(), { once: true });
  document.body.append(dialog);
  dialog.showModal();
  loadInto(body, api.get(runApi(run.id, '/analyze'), { signal: scope.signal }), ({ argv_summary }) => {
    confirm.disabled = false;
    return h('div', { class: 'run-stack' }, h('p', { class: 'secondary' }, 'Docker generates the report, cycle CSV and diagnostic sidecar from the local recording.'),
      h('pre', { class: 'run-code command-preview' }, argv_summary));
  }, scope.signal, 'Analysis unavailable');

  async function start() {
    confirm.disabled = true;
    try {
      const { job } = await api.post(runApi(run.id, '/analyze'), {});
      jobsState.refresh({ force: true });
      toast('Analysis job started.', 'ok');
      if (scope.signal.aborted) return;
      actions.replaceChildren(link('Open job', `#/jobs/${encodeURIComponent(job.id)}`), close);
      const status = h('div', { class: 'secondary', role: 'status' }, 'Analysis is running.');
      live = logview({
        async fetch(offset) {
          const outcome = await api.get(`/api/jobs/${encodeURIComponent(job.id)}/log?offset=${offset}`, { signal: scope.signal });
          if (outcome.finished) {
            const result = await api.get(`/api/jobs/${encodeURIComponent(job.id)}`, { signal: scope.signal });
            const success = result.state === 'succeeded';
            status.textContent = success ? 'Analysis complete.' : `Analysis ${result.state}. See the job log below.`;
            toast(status.textContent, success ? 'ok' : 'bad');
            refresh();
          }
          return outcome;
        },
      });
      body.replaceChildren(status, live);
    } catch (error) {
      if (scope.signal.aborted) return;
      toast(error.message, 'bad');
      confirm.disabled = false;
    }
  }
}

export default function runDetail({ params, signal, navigate, setTitle }) {
  setTitle('Recordings');
  const current = Object.hasOwn(views, params.tab) ? params.tab : 'overview';
  const page = h('div', { class: 'run-stack' });
  let renderController;
  function show() {
    renderController?.abort();
    renderController = new AbortController();
    const scope = AbortSignal.any([signal, renderController.signal]);
    return loadInto(page, api.get(runApi(params.id), { signal: scope }), (run) => {
      setTitle(run.id);
      const analyze = () => analyzeDialog(run, signal, show);
      const content = views[current](run, scope, analyze);
      const navigation = tabs({ items, active: current, onChange: (tab) => {
        if (tab === current) return;
        focusTab = [run.id, tab];
        navigate(runHref(run.id, tab));
      } });
      if (focusTab?.[0] === run.id && focusTab[1] === current) {
        queueMicrotask(() => { if (!scope.aborted) navigation.querySelector('[aria-selected="true"]')?.focus(); });
      }
      focusTab = null;
      const recordedStart = Number.isFinite(run.bag.start_epoch_s) ? new Date(run.bag.start_epoch_s * 1000) : null;
      const started = Number.isFinite(recordedStart?.getTime()) ? recordedStart.toISOString() : run.created;
      const heading = h('header', { class: 'run-page-heading' },
        h('a', { href: '#/runs', class: 'run-back' }, '‹ All recordings'),
        h('div', { class: 'run-detail-top' }, h('h1', null, run.id),
          h('div', { class: 'run-actions' },
            !run.analysis.report && run.source === 'trial' ? button({ label: 'Analyze', variant: 'primary', size: 'small',
              onclick: analyze }) : null,
            run.analysis.report ? h('a', { class: 'button button-secondary button-small', download: 'mpc_run_report.json',
              href: runApi(run.id, '/report') }, 'Download report JSON') : null,
            run.reference.id && run.reference.recorded_sha256 ? link('Find in current raceline catalog', `#/maps/${encodeURIComponent(run.reference.map_id ?? run.track ?? '')}?lines=${encodeURIComponent(run.reference.id)}`) : null)),
        h('div', { class: 'run-meta' }, outcomeBadge(run.outcome.kind),
          badge(run.track ? trackName(run.track) : run.source === 'imported' ? 'Imported' : 'Track unknown'),
          h('time', { datetime: started, title: 'Started' }, dateTime(started)),
          h('span', null, withUnit(run.bag.duration_s, 's', 2)),
          run.commit.sha ? h('span', { class: 'badge mono', title: run.commit.sha }, short(run.commit.sha)) : null));
      const element = h('div', { class: 'run-stack' }, heading, navigation,
        h('div', { id: 'run-panel', role: 'tabpanel', 'aria-label': items.find(({ id }) => id === current).label }, content));
      element.ready = content.ready;
      return element;
    }, scope, 'Run unavailable');
  }
  trackReady(signal, show());
  return page;
}
