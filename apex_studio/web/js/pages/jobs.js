import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { ago, dateTime, duration } from '../core/format.js';
import { icon } from '../core/icons.js';
import { jobsState, trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { drawer } from '../ui/drawer.js';
import { empty } from '../ui/empty.js';
import { segmented } from '../ui/form.js';
import { logview } from '../ui/logview.js';
import { modal } from '../ui/modal.js';
import { skeleton } from '../ui/skeleton.js';
import { statusdot } from '../ui/statusdot.js';

const filters = ['all', 'queued', 'running', 'succeeded', 'failed', 'stopped'];
const capitalize = (text) => text[0].toUpperCase() + text.slice(1);

function jobRow(job, selected) {
  return h('a', {
    class: 'job-row', href: `#/jobs/${encodeURIComponent(job.id)}`, 'aria-current': job.id === selected ? 'page' : null,
  }, h('div', { class: 'job-row-title' }, statusdot(job.state), h('strong', null, job.title), icon('chevron', 15)),
  h('div', { class: 'job-row-facts' }, badge(job.kind), h('span', null, capitalize(job.state)),
    h('span', null, duration(job.started, job.ended)), h('span', null, ago(job.started))));
}

function describe(data) {
  if (typeof data === 'string') return data || '—';
  if (!data || !Object.keys(data).length) return '—';
  if (Array.isArray(data)) return data.join('\n');
  return Object.entries(data).map(([key, value]) => `${key}=${value}`).join('\n');
}

function jobFacts(job) {
  const pair = (label, value, className) => [h('dt', null, label), h('dd', { class: className }, value)];
  const links = Object.entries(job.links ?? {});
  return h('dl', { class: 'job-facts' },
    pair('Command', describe(job.argv_summary), 'mono'),
    pair('Working directory', job.cwd, 'mono'),
    pair('Environment', describe(job.env_summary), 'mono'),
    pair('Started', dateTime(job.started)),
    pair('Ended', dateTime(job.ended)),
    pair('Exit code', job.exit_code ?? '—', 'mono'),
    links.length ? pair('Links', h('ul', { class: 'job-links' }, links.map(([key, value]) =>
      h('li', null, key === 'run_id' ? h('a', {
        class: 'table-link', href: `#/runs/${encodeURIComponent(value)}`,
      }, `Run ${value}`) : `${key.replaceAll('_', ' ')} · ${value}`)))) : null);
}

export default function jobs({ params, query, signal, setTitle, navigate }) {
  setTitle('Jobs');
  const selected = params.id;
  const endpoint = selected ? `/api/jobs/${encodeURIComponent(selected)}` : '';
  let filter = filters.includes(query.get('state')) ? query.get('state') : 'all';
  let known = null, log, confirmation, stopRequested = false;
  const list = h('div', { class: 'jobs-list' }, skeleton({ label: 'Loading jobs' }));
  const total = h('span', { class: 'jobs-total secondary' });
  const listHeading = h('header', { class: 'job-list-heading' }, h('h2', { class: 'section-title' }, 'Job history'), total);
  const listPanel = h('section', { class: 'card job-list-panel' }, listHeading,
    segmented({ label: 'Job state', options: filters.map((value) => ({ value, label: capitalize(value) })), value: filter,
      onChange: (value) => { filter = value; renderList(jobsState.value); } }), list);
  const detailHeading = h('header', { class: 'job-detail-heading' });
  const facts = h('div', { class: 'job-facts-region' }, skeleton({ label: 'Loading job details' }));
  const logRegion = h('div');
  const detail = h('section', { class: 'card job-detail', 'aria-label': 'Job details' }, detailHeading, facts, logRegion);
  const split = h('div', { class: `jobs-layout${selected ? ' has-job' : ''}` }, listPanel, selected ? detail : null);
  const root = h('div', { class: 'jobs-page' }, h('header', { class: 'page-heading' },
    h('h1', null, 'Jobs'), h('p', { class: 'secondary' }, 'Inspect execution details, status, and command output.')), split);

  function renderList({ data, error }) {
    if (error && !data) {
      list.replaceChildren(empty({ icon: 'warning', title: 'Jobs unavailable', text: error.message,
        action: button({ label: 'Retry', icon: 'refresh', onclick: () => jobsState.refresh() }) }));
      return;
    }
    if (!data) return;
    const visible = data.filter((job) => filter === 'all' || job.state === filter);
    total.textContent = `${visible.length} ${visible.length === 1 ? 'job' : 'jobs'}`;
    const focused = list.contains(document.activeElement) ? document.activeElement.getAttribute('href') : null;
    if (visible.length) list.replaceChildren(...visible.map((job) => jobRow(job, selected)));
    else list.replaceChildren(empty({
      icon: 'jobs', title: filter === 'all' ? 'No jobs yet' : `No ${filter} jobs`,
      text: filter === 'all' ? 'This workspace has no recorded jobs.' : 'Choose another job state to see more results.',
    }));
    if (focused) Array.from(list.querySelectorAll('a')).find((link) => link.getAttribute('href') === focused)?.focus();
    const update = data.find((job) => job.id === selected);
    if (known && update && JSON.stringify(known) !== JSON.stringify(update)) showJob(update);
  }

  function confirmStop(job) {
    if (confirmation?.open) return;
    const feedback = h('p', { class: 'dialog-error', role: 'alert', hidden: true });
    const submit = button({ label: 'Stop job', icon: 'stop', variant: 'danger', onclick: async () => {
      submit.disabled = true;
      cancel.disabled = true;
      feedback.hidden = true;
      try {
        await api.post(`${endpoint}/stop`, {});
        if (signal.aborted) return;
        stopRequested = true;
        confirmation.close();
        toast('Stop requested.');
        showJob(known);
        jobsState.refresh({ force: true });
      } catch (error) {
        if (signal.aborted) return;
        feedback.textContent = error.message;
        feedback.hidden = false;
        submit.disabled = false;
        cancel.disabled = false;
        jobsState.refresh({ force: true });
      }
    } });
    const cancel = button({ label: 'Cancel', onclick: () => confirmation.close() });
    cancel.setAttribute('autofocus', '');
    confirmation = modal({ title: 'Stop this job?', body: [h('p', null,
      `Send an interrupt to ${job.title} and its process group.`), feedback],
    actions: [cancel, submit], onClose: (event) => event.currentTarget.remove() });
    root.append(confirmation);
    confirmation.showModal();
  }

  function showJob(job) {
    known = job;
    detailHeading.replaceChildren(h('div', null,
      h('div', { class: 'job-detail-tags' }, badge(job.kind), h('span', { class: 'state-label' },
        statusdot(job.state), capitalize(job.state))),
      h('h2', null, job.title)), job.state === 'running' ? button({
      label: stopRequested ? 'Stop requested' : 'Stop', icon: 'stop', variant: 'danger', size: 'small',
      disabled: stopRequested, onclick: () => confirmStop(job),
    }) : null);
    facts.replaceChildren(jobFacts(job));
  }

  jobsState.subscribe(renderList, signal);
  const pending = [jobsState.load()];
  if (selected) {
    const media = matchMedia('(max-width: 899px)');
    const back = () => navigate('/jobs' + (filter === 'all' ? '' : `?state=${filter}`));
    const narrow = drawer({ title: 'Job details', onClose: () => { if (!signal.aborted && media.matches) back(); } });
    root.append(narrow);
    function layout() {
      if (media.matches) {
        narrow.querySelector('.dialog-body').append(detail);
        if (!narrow.open) narrow.showModal();
      } else {
        if (narrow.open) narrow.close();
        split.append(detail);
      }
    }
    media.addEventListener('change', layout, { signal });
    queueMicrotask(() => { if (!signal.aborted) layout(); });
    pending.push(api.get(endpoint, { signal }).then(async (job) => {
      if (signal.aborted) return;
      const snapshot = jobsState.value.data?.find((item) => item.id === job.id);
      showJob(job.state === 'running' && snapshot?.ended && snapshot.ended >= job.started ? snapshot : job);
      log = logview({ fetch: (offset) => api.get(`${endpoint}/log?offset=${offset}`, { signal }) });
      logRegion.append(log);
      await log.ready;
    }).catch((error) => {
      if (!signal.aborted) facts.replaceChildren(empty({ icon: 'warning', title: 'Job unavailable', text: error.message,
        action: button({ label: 'All jobs', onclick: back }) }));
    }));
  }
  trackReady(signal, Promise.all(pending));
  return { el: root, destroy: () => log?.destroy() };
}
