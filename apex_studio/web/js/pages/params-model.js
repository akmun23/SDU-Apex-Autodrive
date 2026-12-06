export const NAME = /^[A-Za-z0-9_-]{1,48}$/;
export const COMPONENTS = [['mpc', 'MPC'], ['localization', 'Localization'], ['bridge', 'Bridge']];

const sign = (value) => (value > 0 ? '+' : '−');

export function formatValue(record, value = record.value) {
  if (value == null) return '—';
  if (record.type === 'float') return Number.isInteger(value) ? value.toFixed(1) : String(value);
  if (record.type === 'list' || record.type === 'map') return JSON.stringify(value);
  return String(value);
}

export function stepFor(record) {
  if (record.type === 'int') return 1;
  const size = Math.abs(record.value);
  return size > 0 ? 10 ** (Math.floor(Math.log10(size)) - 1) : 0.1;
}

/** One step up or down, rounded to the step's own precision so repeated clicks do not accumulate float noise. */
export function bump(record, current, direction) {
  const step = stepFor(record);
  const digits = Math.max(0, -Math.floor(Math.log10(step)));
  return Number((current + direction * step).toFixed(digits));
}

export function parseEdit(record, text) {
  const trimmed = String(text).trim();
  if (trimmed === '') return { error: 'Enter a number.' };
  const value = Number(trimmed);
  if (!Number.isFinite(value)) return { error: 'Enter a finite number.' };
  if (record.type === 'int' && !Number.isInteger(value)) return { error: 'Use a whole number.' };
  return { value };
}

export function deltaText(base, value) {
  if (!Number.isFinite(base) || !Number.isFinite(value) || value === base) return '';
  const change = value - base;
  if (base === 0) return `${sign(change)}${Math.abs(change)}`;
  const percent = Math.abs(change / base) * 100;
  return `${sign(change / base)}${percent >= 100 ? percent.toFixed(0) : percent.toFixed(1)} %`;
}

export const nameError = (name) => (NAME.test(name) ? '' : 'Use 1 to 48 letters, digits, dashes or underscores.');

/** The edits that differ from the base values, as the overlay body expects them. */
export function changedValues(records, edits) {
  const changed = {};
  for (const record of records) {
    if (edits.has(record.key) && edits.get(record.key) !== record.value) changed[record.key] = edits.get(record.key);
  }
  return changed;
}

export function editorRecords(profile, showAll) {
  return profile.parameters.filter((record) => record.overlayable && (showAll || record.tuned));
}

export function matches(record, query) {
  const needle = query.trim().toLowerCase();
  return !needle || [record.key, record.label, record.group, record.description ?? ''].some((text) => text.toLowerCase().includes(needle));
}

export function groupRecords(profile, query) {
  return profile.groups
    .map((name) => ({ name, records: profile.parameters.filter((record) => record.group === name && matches(record, query)) }))
    .filter((group) => group.records.length);
}

export function diffGroups(rows, query) {
  const shown = rows.filter((row) => matches(row, query));
  return [...new Set(shown.map((row) => row.group))].map((name) => ({ name, rows: shown.filter((row) => row.group === name) }));
}

export function profileLabel(profile) {
  const name = profile.component === 'mpc' ? profile.name.replace(/^mpc /, '') : profile.name;
  return name[0].toUpperCase() + name.slice(1);
}
