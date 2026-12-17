import { h } from './dom.js';
import { settlePage } from './store.js';
import { empty } from '../ui/primitives.js';

const routes = [];

export function route(pattern, loader) {
  routes.push({ pattern, loader });
}

export function matchRoute(pattern, path) {
  const parts = path.split('/');
  const params = {};
  let cursor = 0;
  for (const part of pattern.split('/')) {
    if (part.startsWith(':')) {
      const optional = part.endsWith('?');
      const value = parts[cursor];
      if (!value && !optional) return null;
      if (value) {
        try {
          params[part.slice(1, optional ? -1 : undefined)] = decodeURIComponent(value);
        } catch {
          return null;
        }
        cursor += 1;
      }
    } else if (parts[cursor++] !== part) return null;
  }
  return cursor === parts.length ? params : null;
}

function fallback(title, text) {
  return h('section', { class: 'route-message' }, empty({
    icon: 'route', title, text,
    action: h('a', { class: 'button button-primary', href: '#/' }, 'Home'),
  }));
}

export function startRouter(outlet, setTitle) {
  let active;
  function navigate(path) {
    location.hash = path.startsWith('#') ? path : `#${path}`;
  }
  async function render() {
    const initial = !document.body.dataset.ready;
    active?.controller.abort();
    active?.destroy?.();
    const controller = new AbortController();
    const view = { controller };
    active = view;
    const { signal } = controller;
    const source = location.hash.slice(1) || '/';
    const split = source.indexOf('?');
    const path = (split < 0 ? source : source.slice(0, split)).replace(/\/$/, '') || '/';
    const query = new URLSearchParams(split < 0 ? '' : source.slice(split + 1));
    try {
      for (const entry of routes) {
        const params = matchRoute(entry.pattern, path);
        if (!params) continue;
        const page = await entry.loader();
        if (signal.aborted) return;
        const result = page.default({ params, query, signal, navigate,
          setTitle: (title) => { if (!signal.aborted) setTitle(title, path); } });
        outlet.replaceChildren(result.el ?? result);
        view.destroy = result.destroy;
        if (!initial) {
          outlet.focus({ preventScroll: true });
          window.scrollTo(0, 0);
        }
        await settlePage(signal);
        return;
      }
      setTitle('Page not found', path);
      outlet.replaceChildren(fallback('Page not found', 'Choose a destination from the navigation rail.'));
    } catch (error) {
      if (signal.aborted) return;
      setTitle('Page unavailable', path);
      outlet.replaceChildren(fallback('Page unavailable', error.message));
    } finally {
      if (!signal.aborted && initial) document.body.dataset.ready = '1';
    }
    if (!initial) outlet.focus();
  }
  window.addEventListener('hashchange', render);
  render();
}
