import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { ago, duration } from '../core/format.js';
import { trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { empty } from '../ui/empty.js';
import { switch as toggle } from '../ui/form.js';
import { kpi } from '../ui/kpi.js';
import { logview } from '../ui/logview.js';
import { skeleton } from '../ui/skeleton.js';
import { advance, isFinished, resultChip, runnable, sequenceSummary, startSequence, totals } from './tests-model.js';

const POLL = 1500;

export default function tests({ signal, setTitle }) {
  setTitle('Tests');
  let suites = [], sequence = null, stopOnFail = true, timer, log = null, shown = null;
  const kpis = h('div', { class: 'tests-kpis' });
  const grid = h('div', { class: 'tests-grid' }, skeleton({ lines: 6 }));
  const logSlot = h('div', { class: 'tests-log' });
  const runAll = button({ label: 'Run all', icon: 'play', variant: 'primary', onclick: () => begin(runnable(suites).map(({ id }) => id)) });
  const status = h('span', { class: 'secondary', role: 'status' });

  function showLog(jobId, label) {
    if (shown === jobId) return;
    shown = jobId;
    log?.destroy();
    log = logview({ fetch: (offset) => api.get(`/api/jobs/${encodeURIComponent(jobId)}/log?offset=${offset}`, { signal }), label: `${label} log`, tools: true });
    logSlot.replaceChildren(card({ title: label, subtitle: `Job ${jobId}`, body: log }));
  }

  async function startSuite(id) {
    const { job } = await api.post('/api/tests/run', { suite: id });
    showLog(job.id, suites.find((suite) => suite.id === id)?.label ?? id);
    return job.id;
  }

  async function begin(ids) {
    if (!ids.length) return;
    sequence = { ...startSequence(ids, stopOnFail), jobId: null };
    await continueSequence();
  }

  async function continueSequence() {
    while (sequence?.current) {
      try {
        sequence.jobId = await startSuite(sequence.current);
        break;
      } catch (error) {
        toast(error.message, 'bad');
        sequence = advance(sequence, 'failed');
      }
    }
    await finishIfDone();
    await refresh();
  }

  async function finishIfDone() {
    if (sequence && !sequence.current) {
      const { passed, failed, skipped } = sequenceSummary(sequence);
      toast(`Run all finished: ${passed} passed, ${failed} did not pass${skipped ? `, ${skipped} skipped` : ''}.`, failed ? 'bad' : 'ok');
      sequence = null;
    }
  }

  async function run(id) {
    try {
      await startSuite(id);
    } catch (error) {
      toast(error.message, 'bad');
    }
    await refresh();
  }

  async function stop(suite) {
    try {
      await api.post(`/api/jobs/${encodeURIComponent(suite.running)}/stop`, {});
    } catch (error) {
      toast(error.message, 'bad');
    }
    await refresh();
  }

  function suiteCard(suite) {
    const chip = resultChip(suite.running ? { state: 'running' } : suite.last);
    const last = suite.last;
    const busy = Boolean(suite.running);
    return h('article', { class: 'test-card card', dataset: { state: suite.running ? 'running' : last?.state ?? 'never' } },
      h('header', null, h('h3', null, suite.label), h('a', { class: 'repo-chip-link', href: `#/repo/${suite.component}` }, suite.component)),
      h('code', { class: 'test-command mono secondary' }, suite.command),
      h('div', { class: 'test-result' }, badge(chip.label, chip.tone),
        h('span', { class: 'secondary' }, last && !busy ? [last.duration_s != null ? `${last.duration_s} s · ` : '', ago(last.ended ?? last.started)] : busy ? 'In progress' : 'No run yet')),
      suite.unavailable ? h('p', { class: 'secondary' }, suite.unavailable) : null,
      h('div', { class: 'test-history', 'aria-label': 'Recent runs' }, suite.history.map((item) => h('button', {
        type: 'button', class: 'test-dot', dataset: { state: item.state }, title: `${resultChip(item).label} · ${ago(item.started)}`,
        'aria-label': `Open log of the run ${ago(item.started)}`, onclick: () => showLog(item.job_id, suite.label) }))),
      h('footer', null,
        busy ? button({ label: 'Stop', icon: 'stop', variant: 'danger', size: 'small', onclick: () => stop(suite) })
          : button({ label: 'Run', icon: 'play', size: 'small', disabled: Boolean(suite.unavailable) || Boolean(sequence), onclick: () => run(suite.id) }),
        last ? button({ label: 'Log', icon: 'code', variant: 'ghost', size: 'small', onclick: () => showLog(suite.running ?? last.job_id, suite.label) }) : null));
  }

  function render() {
    const total = totals(suites);
    kpis.replaceChildren(
      kpi({ label: 'Passing', value: `${total.passing}/${total.suites}`, tone: total.failing ? 'warn' : 'ok', hint: total.never ? `${total.never} never run` : 'every suite has run' }),
      kpi({ label: 'Failing', value: String(total.failing), tone: total.failing ? 'bad' : 'neutral' }),
      kpi({ label: 'Running', value: String(total.running), tone: total.running ? 'info' : 'neutral' }),
      kpi({ label: 'Tests in last runs', value: String(total.tests) }));
    grid.replaceChildren(...suites.map(suiteCard));
    runAll.disabled = Boolean(sequence) || runnable(suites).length === 0;
    status.textContent = sequence?.current ? `Running ${suites.find(({ id }) => id === sequence.current)?.label ?? sequence.current}; ${sequence.queue.length} more queued.` : '';
  }

  async function refresh() {
    clearTimeout(timer);
    try {
      suites = (await api.get('/api/tests/suites', { signal })).suites;
    } catch (error) {
      if (!signal.aborted) grid.replaceChildren(empty({ icon: 'warning', title: 'Test suites unavailable', text: error.message }));
      return;
    }
    if (signal.aborted) return;
    const waiting = sequence?.current ? suites.find(({ id }) => id === sequence.current) : null;
    if (waiting && !waiting.running && waiting.last?.job_id === sequence.jobId && isFinished(waiting.last.state)) {
      sequence = advance(sequence, waiting.last.state);
      render();
      await continueSequence();
      return;
    }
    render();
    if (suites.some(({ running }) => running) || sequence?.current) timer = setTimeout(refresh, POLL);
  }
  trackReady(signal, refresh());

  return {
    el: h('div', { class: 'tests-page' },
      h('header', { class: 'page-heading' }, h('h1', null, 'Tests'),
        h('p', { class: 'secondary' }, 'Run the repository test suites as jobs and read their results and logs.')),
      h('div', { class: 'tests-toolbar' }, runAll, toggle({ label: 'Stop at the first failure', checked: true, onChange: (value) => { stopOnFail = value; } }), status,
        h('a', { class: 'table-link', href: '#/jobs' }, 'All jobs')),
      kpis, grid, logSlot),
    destroy: () => { clearTimeout(timer); log?.destroy(); },
  };
}
