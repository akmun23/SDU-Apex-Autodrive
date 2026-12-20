import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { formatNumber } from '../core/format.js';
import { icon } from '../core/icons.js';
import { systemState, trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { nav } from '../nav.js';
import { button, card, checklist, empty, skeleton } from '../ui/primitives.js';
import { latestRuns } from './runs/list.js';

function startHere() {
  const entries = ['sim', 'runs', 'optimizer'].map((id) => nav.find((item) => item.id === id));
  return h('div', { class: 'quick-list' }, entries.map(({ id, path, icon: name, quick }) =>
    h('a', { class: 'quick-link', href: `#${path}`, dataset: { primary: id === 'sim' } }, icon(name), h('span', null,
      h('strong', null, quick.title), h('small', null, quick.text)), icon('arrow'))));
}

export default function home({ setTitle, signal }) {
  setTitle('Home');
  const facts = h('p', { class: 'secondary' }, 'Checking this machine…');
  const checks = h('div', null, skeleton({ lines: 4, label: 'Loading readiness' }));
  const latest = h('div', { class: 'full-width' }, skeleton({ label: 'Loading latest recordings' }));
  const recheck = button({ label: 'Re-check', icon: 'refresh', size: 'small', onclick: async () => {
    recheck.disabled = true;
    recheck.setAttribute('aria-busy', 'true');
    try {
      await api.post('/api/refresh', {});
      if (signal.aborted) return;
      await Promise.all([systemState.refresh({ force: true }), loadRuns()]);
      if (!signal.aborted) {
        const error = systemState.value.error;
        toast(error ? error.message : 'Readiness refreshed.', error ? 'bad' : 'ok');
      }
    } catch (error) {
      if (!signal.aborted) toast(error.message, 'bad');
    } finally {
      recheck.disabled = false;
      recheck.removeAttribute('aria-busy');
    }
  } });

  async function loadRuns() {
    try {
      const data = await api.get('/api/runs', { signal });
      if (!signal.aborted) latest.replaceChildren(latestRuns(data));
    } catch (error) {
      if (!signal.aborted) latest.replaceChildren(empty({ icon: 'warning', title: 'Recordings unavailable', text: error.message }));
    }
  }

  systemState.subscribe(({ data, error }) => {
    if (error) {
      facts.textContent = 'System status unavailable';
      checks.replaceChildren(empty({ icon: 'warning', title: 'Readiness unavailable', text: error.message }));
    } else if (data) {
      const { host, gpu, repo } = data;
      facts.textContent = [
        `${formatNumber(host.cpus)} CPU cores`, `${formatNumber(host.mem_gb)} GiB RAM`,
        gpu ? `${formatNumber(gpu.memory_mb)} MiB VRAM` : null, repo.branch,
        repo.commit?.slice(0, 7), repo.dirty ? 'Uncommitted changes' : null,
      ].filter(Boolean).join(' · ');
      checks.replaceChildren(checklist(data.checks));
    }
  }, signal);
  trackReady(signal, Promise.all([systemState.load(), loadRuns()]));

  return h('div', { class: 'page-grid home-page' },
    h('header', { class: 'home-intro full-width' }, h('img', { src: '/assets/mark.svg', alt: '', width: 52, height: 52 }),
      h('div', null, h('h1', null, 'SDU Apex Studio'),
        h('p', { class: 'secondary' }, 'Run the race car in Unity, review recordings, or find a faster line.'))),
    h('section', { class: 'full-width' }, card({ title: 'Start here', body: startHere() })),
    latest,
    h('details', { class: 'surface home-system full-width' },
      h('summary', null, 'System readiness'), facts,
      h('div', { class: 'home-check-action' }, recheck), checks));
}
