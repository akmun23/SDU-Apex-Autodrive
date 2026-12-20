import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { toast } from '../../core/toast.js';
import { button, modal } from '../../ui/primitives.js';
import { field, segmented, textInput } from '../../ui/form.js';
import { UPLOAD_LIMIT, importName, toBase64 } from './model.js';

// No `accept` filter: the native chooser maps it to MIME types, which hides PGM files; the server checks every file.
const picker = (onPick) => h('input', {
  class: 'input', type: 'file', onchange: (event) => onPick(event.currentTarget.files[0] ?? null),
});

function readable(file, label) {
  if (!file) throw new Error(`Choose the ${label} file.`);
  if (file.size > UPLOAD_LIMIT) throw new Error(`The ${label} file exceeds ${UPLOAD_LIMIT >> 20} MiB.`);
  return file;
}

/** A dialog that runs `send` and reports the server's refusal in place, so the choices stay on screen. */
function formDialog({ root, title, intro, controls = [], action, send, onDone }) {
  const feedback = h('p', { class: 'dialog-error', role: 'alert', hidden: true });
  const cancel = button({ label: 'Cancel', onclick: () => dialog.close() });
  const submit = button({ ...action, onclick: async () => {
    feedback.hidden = true;
    submit.disabled = cancel.disabled = true;
    try {
      const result = await send();
      dialog.close();
      onDone(result);
    } catch (error) {
      feedback.textContent = error.message;
      feedback.hidden = false;
      submit.disabled = cancel.disabled = false;
    }
  } });
  const dialog = modal({ title,
    body: [h('p', { class: 'secondary' }, intro), h('form', { class: 'maps-import-form',
      onsubmit: (event) => event.preventDefault() }, controls), feedback],
    actions: [cancel, submit], onClose: (event) => event.currentTarget.remove() });
  root.append(dialog);
  dialog.showModal();
}

function nameField(hint) {
  let edited = false;
  const input = textInput({ name: 'name', maxlength: 48, autocomplete: 'off', oninput: () => { edited = true; } });
  return {
    input, control: field({ label: 'Name', input, hint }),
    suggest(file) { if (file && !edited) input.value = importName(file.name); },
  };
}

export function addMap({ root, onDone }) {
  let image = null, metadata = null;
  const name = nameField('Letters, digits, dashes and underscores. The map is listed under this name.');
  const clockwise = h('input', { type: 'checkbox' });
  formDialog({
    root, title: 'Add a map',
    intro: 'Choose the map image and the YAML file that came with it. Both are copied into the workspace.',
    controls: [
      field({ label: 'Map image', hint: 'PNG or binary PGM, eight-bit, at most 1,048,576 pixels.',
        input: picker((file) => { image = file; name.suggest(file); }) }),
      field({ label: 'Map YAML', hint: 'Needs resolution, origin, negate, occupied_thresh and free_thresh.',
        input: picker((file) => { metadata = file; }) }),
      name.control,
      h('label', { class: 'field' }, h('span', null, clockwise, ' This custom track is driven clockwise'),
        h('span', { class: 'secondary' }, 'Confirm only if you know the track direction. Without it, you can still inspect the map.')),
    ],
    action: { label: 'Add map', icon: 'plus', variant: 'primary' },
    send: async () => api.post('/api/maps/import', {
      name: name.input.value.trim(), image: toBase64(await readable(image, 'image').arrayBuffer()),
      yaml: await readable(metadata, 'YAML').text(),
      ...(clockwise.checked ? { official_direction: 'clockwise' } : {}),
    }),
    onDone: ({ map }) => { toast(`Map ${map.name} added.`); onDone(); },
  });
}

export function addRaceline({ root, onDone }) {
  let file = null, kind = 'candidates';
  const name = nameField('Letters, digits, dashes and underscores.');
  formDialog({
    root, title: 'Add a raceline',
    intro: 'Choose a raceline CSV with s_m, x_m and y_m columns. It is copied into the workspace and matched to the map it fits.',
    controls: [
      field({ label: 'Raceline CSV', input: picker((picked) => { file = picked; name.suggest(picked); }) }),
      name.control,
      h('div', { class: 'field' }, h('span', { class: 'field-label' }, 'Kind'),
        segmented({ label: 'Kind', value: kind, onChange: (value) => { kind = value; },
          options: [{ value: 'candidates', label: 'Candidate' }, { value: 'accepted', label: 'Accepted' }] }),
        h('span', { class: 'secondary' }, 'Candidates are lines under evaluation; accepted lines are the ones you trust.')),
    ],
    action: { label: 'Add raceline', icon: 'plus', variant: 'primary' },
    send: async () => api.post('/api/racelines/import', {
      name: name.input.value.trim(), kind, csv: await readable(file, 'CSV').text(),
    }),
    onDone: ({ raceline }) => { toast(`Raceline ${raceline.name} added.`); onDone(); },
  });
}

export function removeMap({ root, map, onDone }) {
  formDialog({
    root, title: `Remove ${map.name}?`,
    intro: 'The map image and YAML are deleted from the workspace. Racelines are kept.',
    action: { label: 'Remove map', variant: 'danger' },
    send: () => api.delete(`/api/maps/${encodeURIComponent(map.id)}`),
    onDone: () => { toast(`Map ${map.name} removed.`); onDone(); },
  });
}

export function removeRaceline({ root, line, onDone }) {
  formDialog({
    root, title: `Remove ${line.name}?`,
    intro: 'The raceline CSV is deleted from the workspace.',
    action: { label: 'Remove raceline', variant: 'danger' },
    send: () => api.delete(`/api/racelines/${encodeURIComponent(line.id)}`),
    onDone: () => { toast(`Raceline ${line.name} removed.`); onDone(); },
  });
}
