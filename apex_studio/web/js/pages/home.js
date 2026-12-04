import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { ago, duration, formatNumber } from '../core/format.js';
import { icon } from '../core/icons.js';
import { jobsState, systemState, trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { nav } from '../nav.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { empty } from '../ui/empty.js';
import { kpi } from '../ui/kpi.js';
import { skeleton } from '../ui/skeleton.js';
import { statusdot } from '../ui/statusdot.js';
import { table } from '../ui/table.js';
import { latestRuns } from './runs/list.js';

const componentGroups = { ros: 'ROS 2 packages', offline: 'Offline tools', data: 'Data & docs' };
const componentIcons = {
  mpc: 'activity', localization: 'route', planning: 'map', control: 'sliders', bridge: 'link',
  msgs: 'layers', optimizer: 'route', studio: 'overview', tools: 'wrench', docs: 'book', docker: 'docker',
  third_party: 'box',
};
const languageColors = { 'C++': 1, Python: 2, JavaScript: 3, 'C#': 4, YAML: 5, CUDA: 6, Markdown: 7 };

function hostTiles(system) {
  const { host, docker, gpu } = system;
  const profile = host.power_profile;
  const tile = (key, label, options) => kpi({
    label: [icon(key, 17), label], ...options,
  });
  const imageCount = Object.values(docker.images).filter(Boolean).length;
  return [
    tile('cpu', 'CPU', { value: formatNumber(host.cpus), unit: 'cores',
      hint: `1 min load · ${formatNumber(host.load?.[0])}` }),
    tile('memory', 'Memory', { value: formatNumber(host.mem_gb), unit: 'GiB', hint: 'Total memory' }),
    tile('power', 'Power profile', { value: profile ? profile[0].toUpperCase() + profile.slice(1) : 'Unavailable',
      hint: profile === 'performance' ? 'Ready for trials' : 'Performance required for trials',
      tone: profile === 'performance' ? 'ok' : 'warn' }),
    tile('gpu', 'GPU', { value: gpu ? gpu.name.replace(/^NVIDIA\s+(GeForce\s+)?/i, '').replace(/\s+GPU$/i, '') : 'Unavailable', hint: gpu ? `${formatNumber(gpu.memory_mb)} MiB VRAM` : 'NVIDIA GPU status' }),
    tile('docker', 'Docker', { value: docker.available ? 'Online' : 'Unavailable', tone: docker.available ? 'ok' : 'warn',
      hint: docker.available ? `${imageCount} of ${Object.keys(docker.images).length} images available` : 'Daemon access required' }),
  ];
}

function readiness(checks) {
  return h('ul', { class: 'readiness-list' }, checks.map(({ label, status, detail, hint }) =>
    h('li', null, h('div', { class: 'check-heading' }, statusdot(status), h('span', null, label),
      h('span', { class: 'sr-only' }, { ok: 'Ready', warn: 'Check required', fail: 'Failed' }[status])),
    h('div', { class: 'check-notes' }, h('span', { class: 'check-detail', title: detail }, detail),
      hint ? h('span', { class: 'check-hint', title: hint }, hint) : null))));
}

function quickActions() {
  const entries = nav.filter(({ quick }) => quick);
  if (!entries.length) return empty({ icon: 'spark', title: 'No quick actions',
    text: 'Shortcuts to Studio workflows appear here when available.' });
  return h('div', { class: 'quick-list' }, entries.map(({ path, icon: name, quick }) =>
    h('a', { class: 'quick-link', href: `#${path}` }, icon(name), h('span', null,
      h('strong', null, quick.title), h('small', null, quick.text)), icon('arrow'))));
}

function componentCard(component) {
  const { id, name, summary, stack, stats } = component;
  const types = Object.entries(stats.lines_by_language).sort((a, b) => b[1] - a[1]);
  const total = types.reduce((sum, [, count]) => sum + count, 0);
  const legend = types.map(([name, count]) => `${name} ${formatNumber(count)} lines`).join(' · ');
  return h('a', { class: 'component surface', href: `#/repo/${encodeURIComponent(id)}` },
    h('div', { class: 'component-head' }, h('span', { class: 'component-icon' }, icon(componentIcons[id] ?? 'box')),
      h('h4', null, name), icon('diagonal', 15)),
    h('p', { class: 'secondary' }, summary),
    h('div', { class: 'component-stack' }, stack.map((text) => badge(text))),
    h('div', { class: 'component-metrics' },
      h('span', null, `${formatNumber(stats.files)} files`), h('span', null, `${formatNumber(total)} lines`)),
    h('div', { class: 'language-bar', role: types.length ? 'img' : null,
      'aria-label': legend || null, title: legend || null }, types.map(([name, count]) =>
      h('span', { style: { flexGrow: count, background: `var(--s${languageColors[name] ?? 8})` } }))));
}

function componentMap(components) {
  return Object.entries(componentGroups).flatMap(([kind, label]) => {
    const group = components.filter((component) => component.kind === kind);
    return group.length ? h('section', { class: 'component-group' },
      h('h3', { class: 'label' }, label), h('div', { class: 'component-grid' }, group.map(componentCard))) : [];
  });
}

function recentJobs(jobs) {
  if (!jobs.length) return h('p', { class: 'secondary' }, 'No jobs yet.');
  return table({
    columns: [
      { key: 'state', label: 'State', render: (state) => h('span', { class: 'state-label' }, statusdot(state), state) },
      { key: 'kind', label: 'Kind', render: (kind) => badge(kind) },
      { key: 'title', label: 'Job', render: (title, job) => h('a', {
        class: 'table-link', href: `#/jobs/${encodeURIComponent(job.id)}`,
      }, title) },
      { key: 'duration', label: 'Duration', numeric: true, sortable: false,
        render: (_, job) => duration(job.started, job.ended) },
      { key: 'started', label: 'Started', numeric: true, render: (started) => ago(started) },
    ],
    rows: jobs.slice(0, 8),
  });
}

export default function home({ setTitle, signal }) {
  setTitle('Overview');
  const repo = h('div', { class: 'repo-chip', 'aria-label': 'Git checkout' },
    icon('branch', 16), h('span', null, 'Reading checkout…'));
  const tiles = h('div', { class: 'host-grid', 'aria-label': 'Host facts' },
    Array.from({ length: 5 }, () => h('div', { class: 'surface kpi' }, skeleton({ lines: 2 }))));
  const checks = h('div', { class: 'readiness-body' }, skeleton({ lines: 5, label: 'Loading readiness' }));
  const mapped = h('div', { class: 'component-map' }, skeleton({ lines: 4, label: 'Loading repository components' }));
  const latest = h('div', { class: 'full-width' }, skeleton({ label: 'Loading latest runs' }));
  const recent = h('div', { class: 'recent-body' }, skeleton({ label: 'Loading jobs' }));
  const recheck = button({ label: 'Re-check', icon: 'refresh', size: 'small', onclick: async () => {
    recheck.disabled = true;
    recheck.setAttribute('aria-busy', 'true');
    try {
      await api.post('/api/refresh', {});
      if (signal.aborted) return;
      await Promise.all([systemState.refresh({ force: true }), loadMap(), loadRuns()]);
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
      if (!signal.aborted) latest.replaceChildren(empty({ icon: 'warning', title: 'Runs unavailable', text: error.message }));
    }
  }

  async function loadMap() {
    try {
      const data = await api.get('/api/repo/components', { signal });
      if (!signal.aborted) mapped.replaceChildren(...componentMap(data.components));
    } catch (error) {
      if (!signal.aborted) mapped.replaceChildren(empty({ icon: 'warning', title: 'Repository map unavailable', text: error.message }));
    }
  }

  systemState.subscribe(({ data, error }) => {
    if (error) {
      checks.replaceChildren(empty({ icon: 'warning', title: 'Readiness unavailable', text: error.message }));
      repo.replaceChildren(icon('branch', 16), h('span', null, 'Checkout unavailable'));
      if (!data) tiles.replaceChildren();
    } else if (data) {
      const git = data.repo;
      repo.replaceChildren(icon('branch', 16), h('span', { class: 'mono' }, git.branch ?? 'Unknown branch'),
        git.commit ? h('span', { class: 'repo-commit mono' }, git.commit.slice(0, 7)) : null,
        git.dirty ? h('span', { class: 'repo-dirty', title: 'Uncommitted changes' },
          statusdot('warn'), h('span', { class: 'sr-only' }, 'Uncommitted changes')) : null);
      tiles.replaceChildren(...hostTiles(data));
      checks.replaceChildren(readiness(data.checks));
    }
  }, signal);
  jobsState.subscribe(({ data, error }) => {
    if (error && !data) recent.replaceChildren(empty({ icon: 'warning', title: 'Jobs unavailable', text: error.message }));
    else if (data) {
      const focus = document.activeElement?.closest('.table-link');
      const href = recent.contains(focus) ? focus.getAttribute('href') : null;
      recent.replaceChildren(recentJobs(data));
      if (href) Array.from(recent.querySelectorAll('a')).find((link) => link.getAttribute('href') === href)?.focus();
    }
  }, signal);
  trackReady(signal, Promise.all([systemState.load(), jobsState.load(), loadMap(), loadRuns()]));

  return h('div', { class: 'page-grid home-page' },
    h('header', { class: 'home-intro full-width' }, h('img', { src: '/assets/mark.svg', alt: '', width: 52, height: 52 }),
      h('div', { class: 'home-intro-copy' }, h('h1', null, 'SDU Apex Studio'),
        h('p', { class: 'secondary' }, 'Check host readiness, explore the repository, and monitor jobs.')), repo),
    h('div', { class: 'full-width' }, tiles),
    h('div', { class: 'readiness-column' }, card({ title: 'Readiness', actions: recheck, body: checks })),
    h('div', { class: 'quick-column' }, card({ title: 'Quick actions', body: quickActions() })),
    latest,
    h('section', { class: 'full-width repository-section', 'aria-labelledby': 'repository-heading' },
      h('h2', { id: 'repository-heading', class: 'section-title' }, 'Repository map'), mapped),
    h('div', { class: 'full-width' }, card({ title: 'Jobs', actions: h('a', {
      class: 'button button-ghost button-small', href: '#/jobs',
    }, 'All jobs', icon('arrow', 16)), body: recent })));
}
