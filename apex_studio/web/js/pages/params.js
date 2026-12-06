import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { dateTime } from '../core/format.js';
import { icon } from '../core/icons.js';
import { trackReady } from '../core/store.js';
import { toast } from '../core/toast.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { drawer } from '../ui/drawer.js';
import { empty } from '../ui/empty.js';
import { field, number, select, switch as toggle, textInput } from '../ui/form.js';
import { modal } from '../ui/modal.js';
import { skeleton } from '../ui/skeleton.js';
import { tabs } from '../ui/tabs.js';
import { COMPONENTS, bump, changedValues, deltaText, diffGroups, editorRecords, formatValue, groupRecords, nameError,
  parseEdit, profileLabel } from './params-model.js';

function valueCell(record, value = record.value) {
  if (value == null) return h('span', { class: 'param-missing' }, 'not set');
  if (record.type === 'bool') return badge(String(value), value ? 'ok' : 'neutral');
  return h('span', { class: 'param-value mono', title: record.type }, formatValue(record, value),
    record.unit ? h('small', null, ` ${record.unit}`) : null,
    record.default ? h('small', { class: 'param-default', title: 'Not set in the profile file; the runtime default applies' }, ' default') : null);
}

function keyCell(record, toggleRow) {
  const label = h('strong', null, record.label);
  return h('div', { class: 'param-name' },
    toggleRow ? h('button', { type: 'button', class: 'param-toggle', 'aria-expanded': 'false', 'aria-label': `Describe ${record.label}`,
      onclick: toggleRow }, icon('chevron', 13)) : h('span', { class: 'param-toggle-spacer', 'aria-hidden': 'true' }),
    h('div', null, label, h('code', { class: 'param-key' }, record.key)));
}

function describedRow(record, cells) {
  const description = record.description
    ? h('tr', { class: 'param-description', hidden: true }, h('td', { colspan: cells.length }, record.description)) : null;
  const toggleRow = description ? (event) => {
    const open = description.hidden;
    description.hidden = !open;
    event.currentTarget.setAttribute('aria-expanded', String(open));
  } : null;
  return [h('tr', null, h('td', null, keyCell(record, toggleRow)), ...cells.map((cell) => h('td', { class: 'numeric' }, cell))), description];
}

function groupCard(name, count, head, rows, wide = false) {
  return h('section', { class: 'card params-group' },
    h('header', { class: 'card-header' }, h('h2', { class: 'section-title' }, name), badge(String(count))),
    h('div', { class: 'table-wrap' }, h('table', { class: `param-table${wide ? ' param-diff' : ''}` },
      h('thead', null, h('tr', null, head.map((label, index) => h('th', { scope: 'col', class: index ? 'numeric' : null }, label)))),
      h('tbody', null, rows))));
}

export default function params({ query, signal, setTitle }) {
  setTitle('Controller');
  const state = { profiles: [], overlays: [], detail: null, diff: null, search: '' };
  const cache = new Map();
  const toolbarHost = h('div');
  const mainHost = h('div', { class: 'params-main' }, skeleton({ lines: 10, label: 'Loading parameters' }));
  const sideHost = h('div', { class: 'params-side' });
  const root = h('div', { class: 'params-page' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Controller'),
      h('p', { class: 'secondary' },
        'The parameters the runtime launches with, straight from the repository. Build an MPC overlay to try other weights in a simulator trial without editing a config file.')),
    toolbarHost, h('div', { class: 'params-layout' }, mainHost, sideHost));

  const go = (id, against = '') => {
    location.hash = `#/params?profile=${encodeURIComponent(id)}${against ? `&against=${encodeURIComponent(against)}` : ''}`;
  };
  const profileOf = (id) => state.profiles.find((item) => item.id === id);

  async function profileDetail(id) {
    if (!cache.has(id)) cache.set(id, await api.get(`/api/params/${encodeURIComponent(id)}`, { signal }));
    return cache.get(id);
  }

  async function load() {
    try {
      const [{ profiles }, { overlays }] = await Promise.all([api.get('/api/params', { signal }), api.get('/api/params/overlays', { signal })]);
      state.profiles = profiles;
      state.overlays = overlays;
      const wanted = profileOf(query.get('profile')) ?? profileOf('mpc_practice') ?? profiles[0];
      const against = profileOf(query.get('against'));
      state.detail = await profileDetail(wanted.id);
      state.diff = against && against.id !== wanted.id ? await api.get(`/api/params/diff?a=${wanted.id}&b=${against.id}`, { signal }) : null;
      if (signal.aborted) return;
      renderToolbar();
      renderMain();
      renderSide();
    } catch (error) {
      if (!signal.aborted) mainHost.replaceChildren(card({ title: 'Parameters unavailable', body: h('p', { class: 'secondary' }, error.message) }));
    }
  }

  function renderToolbar() {
    const { detail, diff } = state;
    const siblings = state.profiles.filter((item) => item.component === detail.component);
    const mpc = detail.component === 'mpc';
    toolbarHost.replaceChildren(h('section', { class: 'card params-toolbar' },
      tabs({ items: COMPONENTS.map(([id, label]) => ({ id, label })), active: detail.component, onChange: (id) => {
        if (id !== detail.component) go(state.profiles.find((item) => item.component === id).id);
      } }),
      h('div', { class: 'params-controls' },
        h('div', { class: 'params-pills', role: 'group', 'aria-label': 'Profile' }, siblings.map((item) => h('button', {
          type: 'button', class: 'filter-pill', 'aria-pressed': item.id === detail.id, dataset: { profile: item.id },
          onclick: () => go(item.id, diff && item.id !== diff.b.id ? diff.b.id : ''),
        }, profileLabel(item)))),
        siblings.length > 1 ? select({ 'aria-label': 'Compare with', value: diff?.b.id ?? '', onchange: (event) => go(detail.id, event.target.value),
          options: [{ value: '', label: 'Compare with…' }, ...siblings.filter((item) => item.id !== detail.id)
            .map((item) => ({ value: item.id, label: `Compare with ${profileLabel(item)}` }))] }) : null,
        h('input', { class: 'input params-search', type: 'search', placeholder: 'Search parameters', 'aria-label': 'Search parameters',
          value: state.search, oninput: (event) => { state.search = event.target.value; renderMain(); } }),
        h('span', { class: 'params-source mono', title: 'Source file' }, detail.path)),
      mpc ? null : h('p', { class: 'secondary params-note' }, 'Overlays change the MPC only; these parameters are read-only here.')));
  }

  function renderMain() {
    const { detail, diff } = state;
    const show = (...nodes) => mainHost.replaceChildren(...nodes.flat().filter(Boolean));
    if (diff) {
      const [first, second] = [profileLabel(detail), profileLabel(profileOf(diff.b.id))];
      const groups = diffGroups(diff.rows, state.search);
      show(h('p', { class: 'secondary params-summary', role: 'status' }, `${diff.rows.length} differ · ${diff.same} identical between ${first} and ${second}.`),
        groups.map(({ name, rows }) => groupCard(name, rows.length, ['Parameter', first, second, `${second} vs ${first}`],
          rows.flatMap((row) => describedRow(row, [valueCell(row, row.a), valueCell(row, row.b),
            row.status === 'changed' ? h('span', { class: 'param-delta mono' }, typeof row.a === 'number' ? deltaText(row.a, row.b) : '')
              : badge(`Only in ${row.status === 'only_a' ? first : second}`, 'info')])), true)),
        groups.length ? null : empty({ icon: 'search', title: 'No differing parameters match', text: 'Clear the search to see all differences.' }));
      return;
    }
    const groups = groupRecords(detail, state.search);
    show(groups.map(({ name, records }) => groupCard(name, records.length, ['Parameter', 'Value'],
      records.flatMap((record) => describedRow(record, [valueCell(record)])))),
    groups.length ? null : empty({ icon: 'search', title: 'No parameters match', text: 'Try another search term.' }));
  }

  function renderSide() {
    const mpc = state.detail.component === 'mpc';
    sideHost.replaceChildren(card({
      title: 'MPC overlays', subtitle: 'Saved in the workspace and applied on top of the track profile for one trial.',
      actions: mpc ? button({ label: 'New', icon: 'plus', variant: 'primary', size: 'small', onclick: () => openEditor() }) : null,
      body: state.overlays.length ? h('ul', { class: 'overlay-list' }, state.overlays.map(overlayItem))
        : empty({ icon: 'sliders', title: 'No overlays yet', text: mpc ? 'Create one to change weights for a trial.' : 'Open an MPC profile to create one.' }),
    }));
  }

  function overlayItem(overlay) {
    const entries = Object.entries(overlay.values);
    return h('li', { class: 'overlay-item', dataset: { overlay: overlay.id } },
      h('div', { class: 'overlay-head' }, h('strong', null, overlay.id), h('span', { class: 'secondary' }, dateTime(overlay.modified))),
      h('p', { class: 'overlay-values mono' }, entries.slice(0, 3).map(([key, value]) => h('span', null, `${key}: ${value}`)),
        entries.length > 3 ? h('span', { class: 'secondary' }, `+${entries.length - 3} more`) : null),
      h('div', { class: 'overlay-actions' },
        h('a', { class: 'button button-primary button-small', href: `#/sim?overlay=${encodeURIComponent(overlay.id)}` }, 'Use in simulator'),
        button({ label: 'Edit', size: 'small', onclick: () => openEditor(overlay) }),
        button({ label: 'Delete', size: 'small', variant: 'danger', onclick: () => confirmDelete(overlay) })));
  }

  function confirmDelete(overlay) {
    const feedback = h('p', { class: 'dialog-error', role: 'alert', hidden: true });
    const cancel = button({ label: 'Keep', onclick: () => dialog.close() });
    const submit = button({ label: 'Delete overlay', icon: 'close', variant: 'danger', onclick: async () => {
      submit.disabled = cancel.disabled = true;
      try {
        await api.delete(`/api/params/overlay/${encodeURIComponent(overlay.id)}`);
        dialog.close();
        toast(`Deleted overlay ${overlay.id}`);
        await refreshOverlays();
      } catch (error) {
        feedback.textContent = error.message;
        feedback.hidden = false;
        submit.disabled = cancel.disabled = false;
      }
    } });
    const dialog = modal({ title: `Delete ${overlay.id}?`, body: [h('p', null,
      'Runs that already used this overlay keep their own copy.'), feedback], actions: [cancel, submit],
    onClose: (event) => event.currentTarget.remove() });
    root.append(dialog);
    dialog.showModal();
  }

  async function refreshOverlays() {
    state.overlays = (await api.get('/api/params/overlays', { signal })).overlays;
    if (!signal.aborted) renderSide();
  }

  async function openEditor(existing = null) {
    const bases = state.profiles.filter((item) => item.component === 'mpc');
    let base = state.detail.component === 'mpc' ? state.detail : await profileDetail(bases[0].id);
    const edits = new Map(existing ? Object.entries(existing.values) : []);
    const invalid = new Set();
    let showAll = false, replace = Boolean(existing);
    const known = () => new Set(base.parameters.filter((record) => record.overlayable).map((record) => record.key));
    showAll = [...edits.keys()].some((key) => base.parameters.some((record) => record.key === key && !record.tuned));

    const name = textInput({ value: existing?.id ?? '', placeholder: 'e.g. stiff-corners', maxlength: 48, readonly: Boolean(existing),
      'aria-label': 'Overlay name', oninput: () => { replace = Boolean(existing); sync(); } });
    const baseSelect = select({ 'aria-label': 'Base profile', value: base.id, options: bases.map((item) => ({ value: item.id, label: profileLabel(item) })),
      onchange: async (event) => { base = await profileDetail(event.target.value); renderRows(); sync(); } });
    const rows = h('div', { class: 'editor-rows' });
    const summary = h('span', { class: 'secondary', role: 'status' });
    const feedback = h('p', { class: 'dialog-error', role: 'alert', hidden: true });
    const cancel = button({ label: 'Cancel', onclick: () => dialog.close() });
    const save = button({ label: 'Save overlay', icon: 'check', variant: 'primary', onclick: submit });

    function values() {
      const allowed = known();
      return changedValues(base.parameters.filter((record) => allowed.has(record.key)), edits);
    }

    function sync() {
      const count = Object.keys(values()).length;
      const problem = nameError(name.value);
      summary.textContent = count ? `${count} changed parameter${count === 1 ? '' : 's'}` : 'No changes yet';
      name.setAttribute('aria-invalid', String(Boolean(name.value) && Boolean(problem)));
      save.disabled = Boolean(problem) || !count || invalid.size > 0;
      save.querySelector('span').textContent = replace ? 'Replace overlay' : 'Save overlay';
    }

    function editorRow(record) {
      const current = edits.has(record.key) ? edits.get(record.key) : record.value;
      const input = number({ value: current, step: 'any', class: 'input editor-input', 'aria-label': record.label });
      const chip = h('span', { class: 'editor-delta mono' });
      const problem = h('small', { class: 'editor-error', role: 'alert' });
      const reset = button({ label: `Reset ${record.label}`, icon: 'refresh', variant: 'ghost', size: 'icon', onclick: () => apply(record.value) });
      const item = h('div', { class: 'editor-row', dataset: { key: record.key } },
        h('div', { class: 'editor-name' }, h('strong', null, record.label), h('code', { class: 'param-key' }, record.key)),
        h('span', { class: 'editor-base mono' }, `base ${formatValue(record)}`),
        h('div', { class: 'editor-control' },
          button({ label: `Decrease ${record.label}`, icon: 'minus', variant: 'secondary', size: 'icon', onclick: () => apply(bump(record, readNumber(), -1)) }),
          input,
          button({ label: `Increase ${record.label}`, icon: 'plus', variant: 'secondary', size: 'icon', onclick: () => apply(bump(record, readNumber(), 1)) }),
          chip, reset),
        problem);
      function readNumber() {
        const parsed = parseEdit(record, input.value);
        return parsed.error ? record.value : parsed.value;
      }
      function apply(value) {
        input.value = value;
        edit();
      }
      function edit() {
        const parsed = parseEdit(record, input.value);
        problem.textContent = parsed.error ?? '';
        if (parsed.error) invalid.add(record.key);
        else {
          invalid.delete(record.key);
          edits.set(record.key, parsed.value);
        }
        const value = parsed.error ? record.value : parsed.value;
        chip.textContent = deltaText(record.value, value);
        item.dataset.changed = String(value !== record.value);
        reset.hidden = value === record.value && !parsed.error;
        sync();
      }
      input.addEventListener('input', edit);
      chip.textContent = deltaText(record.value, current);
      item.dataset.changed = String(current !== record.value);
      reset.hidden = current === record.value;
      return item;
    }

    function renderRows() {
      invalid.clear();
      const shown = editorRecords(base, showAll);
      rows.replaceChildren(...shown.map(editorRow));
    }

    async function submit() {
      feedback.hidden = true;
      save.disabled = cancel.disabled = true;
      try {
        const { overlay } = await api.post('/api/params/overlay', { name: name.value, base: base.id, values: values(), replace });
        dialog.close();
        toast(`Saved overlay ${overlay.id}`);
        await refreshOverlays();
      } catch (error) {
        if (error.code === 'overlay_exists') replace = true;
        feedback.textContent = error.code === 'overlay_exists'
          ? `An overlay named ${name.value} already exists. Save again to replace it.` : error.message;
        feedback.hidden = false;
        cancel.disabled = false;
        sync();
      }
    }

    const dialog = drawer({
      title: existing ? `Edit overlay ${existing.id}` : 'New MPC overlay',
      body: [
        h('p', { class: 'secondary editor-intro' },
          'Only the parameters you change are written. A trial applies them on top of its track profile, so the base here only sets the starting values.'),
        h('div', { class: 'editor-head' }, field({ label: 'Name', input: name }), field({ label: 'Starting values from', input: baseSelect })),
        toggle({ label: 'Show every numeric parameter', checked: showAll, onChange: (checked) => { showAll = checked; renderRows(); sync(); } }),
        rows, feedback],
      actions: [summary, cancel, save], onClose: (event) => event.currentTarget.remove(),
    });
    renderRows();
    sync();
    root.append(dialog);
    dialog.showModal();
  }

  trackReady(signal, load());
  return root;
}
