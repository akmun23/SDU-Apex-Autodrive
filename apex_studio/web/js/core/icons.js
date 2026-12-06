const paths = {
  overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  jobs: 'M4 5h16v14H4z M8 9l3 3-3 3 M13 15h3',
  search: 'M20 20l-4-4 M18 11a7 7 0 1 1-14 0 7 7 0 0 1 14 0Z',
  panel: 'M3 5h18v14H3z M9 5v14',
  sun: 'M12 3v2 M12 19v2 M3 12h2 M19 12h2 M5.6 5.6 7 7 M17 17l1.4 1.4 M5.6 18.4 7 17 M17 7l1.4-1.4 M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z',
  moon: 'M20.5 14.3A9 9 0 0 1 9.7 3.5 9 9 0 1 0 20.5 14.3Z',
  activity: 'M3 12h4l3-7 4 14 3-7h4',
  branch: 'M6 3a2 2 0 1 0 0 4 2 2 0 0 0 0-4Z M6 17a2 2 0 1 0 0 4 2 2 0 0 0 0-4Z M18 3a2 2 0 1 0 0 4 2 2 0 0 0 0-4Z M6 7v10 M18 7c0 5-6 6-12 6',
  cpu: 'M8 8h8v8H8z M5 5h14v14H5z M9 2v3 M15 2v3 M9 19v3 M15 19v3 M2 9h3 M2 15h3 M19 9h3 M19 15h3',
  memory: 'M3 7h18v10H3z M7 10v4 M12 10v4 M17 10v4 M7 17v2 M12 17v2 M17 17v2',
  power: 'M13 2 4 14h7l-1 8 10-12h-7l1-8Z',
  gpu: 'M3 6h17v11H3z M22 9v5 M6 17v2 M17 17v2 M14 11.5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0Z',
  docker: 'M4 8h4v4H4z M8 8h4v4H8z M12 8h4v4h-4z M8 4h4v4H8z M2 12h18l2-2v3l-2 2c-2 4-5 5-9 5-5 0-8-3-9-8Z',
  refresh: 'M20 7v5h-5 M4 17v-5h5 M6 8a7 7 0 0 1 11-2l3 4 M18 16a7 7 0 0 1-11 2l-3-4',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  diagonal: 'M6 18 18 6 M8 6h10v10',
  chevron: 'm9 6 6 6-6 6',
  code: 'm8 6-6 6 6 6 M16 6l6 6-6 6 M14 4l-4 16',
  map: 'm3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3Z M9 3v15 M15 6v15',
  sliders: 'M5 3v18 M12 3v18 M19 3v18 M2 8h6 M9 15h6 M16 10h6',
  link: 'M10 14l4-4 M8 16l-2 2a3 3 0 0 1-4-4l4-4a3 3 0 0 1 4 0 M16 8l2-2a3 3 0 0 1 4 4l-4 4a3 3 0 0 1-4 0',
  layers: 'm12 3 9 5-9 5-9-5Z M3 12l9 5 9-5 M3 16l9 5 9-5',
  route: 'M4 19h8a3.5 3.5 0 1 0 0-7H9a3.5 3.5 0 0 1 0-7h11 M17 2l3 3-3 3',
  book: 'M3 5h6a3 3 0 0 1 3 3 3 3 0 0 1 3-3h6v14h-6a3 3 0 0 0-3 2 3 3 0 0 0-3-2H3Z M12 8v13',
  box: 'm3 7 9-4 9 4v10l-9 4-9-4Z M3 7l9 4 9-4 M12 11v10',
  wrench: 'M21 7a5 5 0 0 1-7 5l-7 8-3-3 8-7a5 5 0 0 1 5-7l-2 4 2 2Z',
  spark: 'M12 3l2 6 6 3-6 2-2 6-2-6-6-2 6-3Z M19 3v4 M17 5h4',
  close: 'm6 6 12 12 M18 6 6 18',
  copy: 'M8 8h12v12H8z M16 4H4v12',
  minus: 'M5 12h14',
  plus: 'M12 5v14 M5 12h14',
  play: 'M7 4.5v15l12-7.5Z',
  sliders: 'M21 4h-7 M10 4H3 M21 12h-9 M8 12H3 M21 20h-5 M12 20H3 M14 2v4 M8 10v4 M16 18v4',
  check: 'm5 12.5 4.5 4.5L19 7',
  stop: 'M6 6h12v12H6z',
  warning: 'M12 3 2 20h20Z M12 9v4 M12 16v1',
};

export function icon(name, size = 18) {
  if (!paths[name]) return null;
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const attributes = {
    width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
    'stroke-width': 1.65, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    'aria-hidden': 'true', focusable: 'false',
  };
  for (const [key, value] of Object.entries(attributes)) svg.setAttribute(key, value);
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', paths[name]);
  svg.append(path);
  return svg;
}
