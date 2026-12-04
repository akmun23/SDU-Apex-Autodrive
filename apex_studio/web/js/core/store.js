import { api } from './api.js';

export function store(initial) {
  let value = initial;
  const listeners = new Set();
  return {
    get value() { return value; },
    set(next) {
      value = next;
      for (const listener of listeners) listener(value);
    },
    subscribe(listener, signal) {
      if (signal?.aborted) return () => {};
      const close = () => listeners.delete(listener);
      listeners.add(listener);
      signal?.addEventListener('abort', close, { once: true });
      listener(value);
      return close;
    },
  };
}

function resource(path, select = (data) => data) {
  const state = store({ data: null, error: null });
  let pending;
  let loadId = 0;
  function refresh({ force = false } = {}) {
    if (pending && !force) return pending;
    const id = ++loadId;
    pending = api.get(path).then(
      (payload) => {
        if (id === loadId) state.set({ data: select(payload), error: null });
      },
      (error) => {
        if (id === loadId) state.set({ data: state.value.data, error });
      },
    ).finally(() => {
      if (id === loadId) pending = null;
    });
    return pending;
  }
  return {
    get value() { return state.value; },
    subscribe: state.subscribe,
    refresh,
    load: () => pending ?? (state.value.data ? Promise.resolve() : refresh()),
  };
}

export const systemState = resource('/api/system');
export const jobsState = resource('/api/jobs', (data) => data.jobs);

const readiness = new WeakMap();

export function trackReady(signal, promise) {
  const pending = readiness.get(signal) ?? [];
  pending.push(promise);
  readiness.set(signal, pending);
}

export function settlePage(signal) {
  return Promise.allSettled(readiness.get(signal) ?? []);
}
