export const SERIES_LIMIT = 8;
const blue = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced',
  '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e'];
const clamp = (value) => Math.min(1, Math.max(0, value));

export function seriesColor(index, style = getComputedStyle(document.documentElement)) {
  return Number.isInteger(index) && index >= 0 && index < SERIES_LIMIT
    ? style.getPropertyValue(`--s${index + 1}`).trim() : undefined;
}

function blend(a, b, weight) {
  const rgb = [1, 3, 5].map((at) => Math.round(
    parseInt(a.slice(at, at + 2), 16) * (1 - weight) + parseInt(b.slice(at, at + 2), 16) * weight,
  ));
  return `#${rgb.map((value) => value.toString(16).padStart(2, '0')).join('')}`;
}

export function speedRamp(value, theme = 'dark') {
  const t = clamp(value);
  const position = theme === 'light' ? 3 + t * 9 : 10 - t * 10;
  return blend(blue[Math.floor(position)], blue[Math.ceil(position)], position % 1);
}

export function lapRamp(value, theme) {
  return speedRamp(theme === 'light' ? value : 1 - value, theme);
}

export function diverging(value, theme = 'dark') {
  const t = clamp(value);
  const mid = theme === 'light' ? '#efefef' : '#383838';
  return t <= 0.5 ? blend('#338ced', mid, t * 2) : blend(mid, '#eb6263', t * 2 - 1);
}
