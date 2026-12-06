import { api } from './core/api.js';
import { h } from './core/dom.js';
import { icon } from './core/icons.js';
import { jobsState, systemState } from './core/store.js';
import { nav } from './nav.js';
import { button } from './ui/button.js';
import { palette } from './ui/palette.js';
import { statusdot } from './ui/statusdot.js';

function preference(key, value) {
  try {
    if (value !== undefined) localStorage.setItem(key, value);
    else return localStorage.getItem(key);
  } catch {
    // The browser can restrict local storage.
  }
  return null;
}

function hostIndicator(label, status, detail) {
  return h('span', { class: 'host-indicator', title: detail, 'aria-label': `${label}: ${detail}` },
    statusdot(status), h('span', { class: 'host-label' }, label),
    h('span', { class: 'sr-only' }, detail));
}

export function shell() {
  const pageTitle = h('span', { class: 'top-title' }, 'Overview');
  const outlet = h('main', { class: 'content', id: 'content', tabindex: -1 });
  const paletteControl = palette({ items: nav, navigate: (path) => { location.hash = path.startsWith('#') ? path : `#${path}`; } });
  const search = h('button', { type: 'button', class: 'shell-search', 'aria-label': 'Search Studio (Ctrl+K)', 'aria-haspopup': 'dialog',
    onclick: paletteControl.open }, icon('search', 16), h('span', { class: 'search-label' }, 'Search Studio'),
  h('kbd', null, 'Ctrl K'));
  const jobsCount = h('span', { class: 'live-count', hidden: true });
  const links = new Map();
  function navLink(item) {
    const link = h('a', { class: 'nav-link', href: `#${item.path}`, title: item.label,
      onclick: () => { if (narrow.matches && !collapsed) setRail(true); } },
      icon(item.icon, 19), h('span', { class: 'rail-label' }, item.label), item.id === 'jobs' ? jobsCount : null);
    links.set(item, link);
    return link;
  }
  const groups = Map.groupBy(nav.filter(({ group }) => group !== 'Bottom'), ({ group }) => group);
  const railLinks = Array.from(groups, ([group, items]) => h('div', { class: 'rail-group' },
    group === 'Overview' ? null : h('span', { class: 'label rail-label' }, group), items.map(navLink)));
  const railClose = button({ label: 'Collapse navigation', icon: 'close', size: 'icon', variant: 'ghost',
    onclick: () => { setRail(true); toggle.focus(); } });
  railClose.classList.add('rail-close');
  const rail = h('aside', { class: 'rail', id: 'navigation-rail' },
    h('div', { class: 'rail-heading' },
      h('a', { class: 'rail-brand', href: '#/', 'aria-label': 'Apex Studio Home' },
        h('img', { src: '/assets/mark.svg', alt: '', width: 34, height: 34 }),
        h('span', { class: 'rail-label' }, 'Apex Studio')), railClose),
    h('nav', { class: 'rail-nav', 'aria-label': 'Main navigation' }, railLinks,
      h('div', { class: 'rail-footer' }, nav.filter(({ group }) => group === 'Bottom').map(navLink))));

  const host = h('div', { class: 'host-indicators', 'aria-label': 'Host status' });
  const setHost = ({ data, error }) => {
    const docker = !error && data?.docker.available;
    const power = !error && data ? data.host.power_profile : null;
    const gpu = !error && data ? data.gpu : null;
    const inactive = error || data ? 'warn' : 'neutral';
    host.replaceChildren(
      hostIndicator('Docker', docker ? 'ok' : inactive, docker ? 'Online' : data || error ? 'Unavailable' : 'Checking'),
      hostIndicator('Power', power === 'performance' ? 'ok' : inactive, power ?? (data || error ? 'Unavailable' : 'Checking')),
      hostIndicator('GPU', gpu ? 'ok' : inactive, gpu?.name ?? (data || error ? 'Unavailable' : 'Checking')),
    );
  };

  const activity = button({ label: 'Job activity', icon: 'activity', size: 'icon', variant: 'ghost' });
  activity.setAttribute('popovertarget', 'jobs-popover');
  const activityList = h('div', { class: 'popover-jobs' }, h('p', { class: 'secondary' }, 'Loading jobs…'));
  const popover = h('div', { class: 'jobs-popover', id: 'jobs-popover', popover: 'auto', 'aria-label': 'Job activity' },
    h('header', null, h('h2', { class: 'section-title' }, 'Job activity'),
      h('a', { class: 'table-link', href: '#/jobs', onclick: () => popover.hidePopover() }, 'All jobs')),
    activityList);

  let themeChoice = preference('apex-theme');
  const theme = button({ label: 'Toggle theme', icon: 'sun', size: 'icon', variant: 'ghost', onclick: () => {
    themeChoice = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    preference('apex-theme', themeChoice);
    applyTheme();
  } });
  const themeMedia = matchMedia('(prefers-color-scheme: light)');
  function applyTheme() {
    const current = ['dark', 'light'].includes(themeChoice) ? themeChoice : themeMedia.matches ? 'light' : 'dark';
    document.documentElement.dataset.theme = current;
    theme.replaceChildren(icon(current === 'light' ? 'moon' : 'sun', 17));
    const label = `Switch to ${current === 'light' ? 'dark' : 'light'} theme`;
    theme.title = label;
    theme.setAttribute('aria-label', label);
  }

  const toggle = button({ label: 'Toggle navigation rail', icon: 'panel', size: 'icon', variant: 'ghost',
    onclick: () => { setRail(!collapsed); if (narrow.matches && !collapsed) railClose.focus(); } });
  toggle.setAttribute('aria-controls', 'navigation-rail');
  const narrow = matchMedia('(max-width: 899px)');
  let railChoice = preference('apex-rail');
  let collapsed = railChoice ? railChoice === 'compact' : narrow.matches;
  const root = h('div', { class: 'studio-shell' }, h('a', { class: 'skip-link', href: '#content', onclick: (event) => {
    event.preventDefault();
    outlet.focus();
  } }, 'Skip to content'), rail,
  h('div', { class: 'studio-workspace' }, h('header', { class: 'topbar' },
    h('div', { class: 'top-context' }, toggle, pageTitle), search,
    h('div', { class: 'top-actions' }, host, activity, theme)), outlet),
  popover, paletteControl.el);

  function setRail(compact) {
    collapsed = compact;
    railChoice = compact ? 'compact' : 'expanded';
    preference('apex-rail', railChoice);
    applyRail();
  }

  function applyRail() {
    root.dataset.rail = collapsed ? 'compact' : 'expanded';
    toggle.setAttribute('aria-expanded', String(!collapsed));
  }
  applyRail();
  applyTheme();
  narrow.addEventListener('change', () => {
    if (!railChoice) collapsed = narrow.matches;
    applyRail();
  });
  themeMedia.addEventListener('change', applyTheme);
  systemState.subscribe(setHost);
  jobsState.subscribe(({ data, error }) => {
    if (!data) {
      if (error) activityList.replaceChildren(h('p', { class: 'secondary' }, 'Jobs unavailable.'));
      return;
    }
    const active = data.filter(({ state }) => state === 'queued' || state === 'running').length;
    jobsCount.hidden = !active;
    jobsCount.textContent = active;
    jobsCount.setAttribute('aria-label', `${active} active jobs`);
    activityList.replaceChildren(...(data.length ? data.slice(0, 5).map((job) => h('a', {
      href: `#/jobs/${encodeURIComponent(job.id)}`, onclick: () => popover.hidePopover(),
    }, statusdot(job.state), h('span', null, job.title), h('small', null, job.state))) :
      [h('p', { class: 'secondary' }, 'No jobs in this workspace.')]));
  });
  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      paletteControl.open();
    } else if (event.key === 'Escape' && narrow.matches && !collapsed && rail.contains(document.activeElement)) {
      setRail(true);
      toggle.focus();
    }
  });

  function pollHost() {
    if (!document.hidden) systemState.refresh();
  }
  document.addEventListener('visibilitychange', pollHost);
  if (!document.hidden) systemState.load();
  setInterval(pollHost, 10000);
  jobsState.load();
  let jobsTimer;
  const closeEvents = api.events(() => {
    if (jobsTimer) return;
    jobsTimer = setTimeout(() => {
      jobsTimer = null;
      jobsState.refresh({ force: true });
    }, 80);
  });
  window.addEventListener('pagehide', (event) => {
    if (!event.persisted) closeEvents();
  });

  return {
    el: root, outlet,
    setTitle(title, path) {
      pageTitle.textContent = title;
      document.title = `${title} · Apex Studio`;
      for (const [item, link] of links) {
        const match = item.path === path || (item.path !== '/' && path.startsWith(`${item.path}/`));
        if (match) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
      }
    },
  };
}
