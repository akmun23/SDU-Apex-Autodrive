// Pure helpers for the repository pages: architecture layout, file facts, links, CSV preview, tab rules.

export const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'files', label: 'Files' },
  { id: 'config', label: 'Config' },
  { id: 'interfaces', label: 'Interfaces' },
  { id: 'tests', label: 'Tests' },
  { id: 'docs', label: 'Docs' },
];

export function interfaceSections(interfaces) {
  const sections = ['messages', 'launch', 'console_scripts', 'targets', 'util', 'modules', 'policies', 'groups', 'dockerfiles',
    'scripts', 'index', 'routes'];
  return sections.filter((key) => interfaces?.[key]?.length);
}

export function applicableTabs(detail) {
  const has = {
    overview: true,
    files: true,
    config: detail.configs.length > 0 || Boolean(detail.interfaces.profiles?.length),
    interfaces: interfaceSections(detail.interfaces).length > 0,
    tests: detail.test_files.length > 0 || detail.tests.files > 0,
    docs: detail.docs.length > 0,
  };
  return TABS.filter(({ id }) => has[id]);
}

export function resolveTab(detail, requested) {
  const tabs = applicableTabs(detail);
  return tabs.some(({ id }) => id === requested) ? requested : 'overview';
}

export function formatSize(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KiB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MiB`;
}

export function breadcrumbs(path) {
  const parts = path.split('/').filter(Boolean);
  return parts.map((name, index) => ({ name, path: parts.slice(0, index + 1).join('/'), last: index === parts.length - 1 }));
}

export function fileHref(path, line, end) {
  const params = new URLSearchParams({ path });
  if (line) params.set('line', String(line));
  if (end && end !== line) params.set('end', String(end));
  return `#/repo/file?${params}`;
}

export function vscodeUri(root, path, line) {
  const absolute = `${root.replace(/\/$/, '')}/${path}`;
  return `vscode://file${absolute.split('/').map(encodeURIComponent).join('/')}${line ? `:${line}` : ''}`;
}

export function lineRange(query, total) {
  const start = Number.parseInt(query.get('line') ?? '', 10);
  if (!Number.isInteger(start) || start < 1 || start > total) return null;
  const end = Number.parseInt(query.get('end') ?? '', 10);
  return { start, end: Number.isInteger(end) && end >= start ? Math.min(end, total) : start };
}

export function statusLabel(status) {
  const letters = status.replaceAll(' ', '');
  if (status === '??') return 'untracked';
  if (letters.includes('D')) return 'deleted';
  if (letters.includes('A')) return 'added';
  if (letters.includes('R')) return 'renamed';
  return 'modified';
}

export function languageTotals(components) {
  const totals = new Map();
  for (const { stats } of components) {
    for (const [language, lines] of Object.entries(stats.lines_by_language)) totals.set(language, (totals.get(language) ?? 0) + lines);
  }
  return [...totals].map(([language, lines]) => ({ language, lines })).sort((a, b) => b.lines - a.lines);
}

export function repositoryTotals(components) {
  return components.reduce((sum, { stats, tests }) => ({
    files: sum.files + stats.files,
    lines: sum.lines + Object.values(stats.lines_by_language).reduce((a, b) => a + b, 0),
    tests: sum.tests + tests.files,
  }), { files: 0, lines: 0, tests: 0 });
}

// --- CSV -------------------------------------------------------------------------------------------------------------

function splitRow(line, delimiter) {
  const row = [];
  let current = '';
  let quoted = false;
  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    if (quoted) {
      if (char === '"' && line[index + 1] === '"') {
        current += '"';
        index += 1;
      } else if (char === '"') quoted = false;
      else current += char;
    } else if (char === '"') quoted = true;
    else if (char === delimiter) {
      row.push(current);
      current = '';
    } else current += char;
  }
  row.push(current);
  return row;
}

// The header is the last commented line that has columns (a leading "# witness" tag line is skipped), else the first line.
export function parseCsv(text, limit = 200) {
  const lines = text.split(/\r?\n/).filter((line) => line.trim());
  const firstData = lines.findIndex((line) => !line.startsWith('#'));
  const commented = (firstData < 0 ? lines : lines.slice(0, firstData)).filter((line) => /[,;\t]/.test(line)).at(-1);
  const body = lines.slice(firstData < 0 ? lines.length : firstData + (commented ? 0 : 1)).filter((line) => !line.startsWith('#'));
  const headerLine = (commented ?? lines[firstData])?.replace(/^#\s*/, '');
  if (headerLine === undefined) return { header: [], rows: [], total: 0, numeric: [] };
  const delimiter = [',', ';', '\t'].map((mark) => [mark, headerLine.split(mark).length]).sort((a, b) => b[1] - a[1])[0][0];
  const header = splitRow(headerLine, delimiter).map((cell) => cell.trim());
  const rows = body.slice(0, limit).map((line) => splitRow(line, delimiter));
  const numeric = header.map((_, column) => rows.length > 0 && rows.every((row) => row[column] === undefined || row[column] === ''
    || Number.isFinite(Number(row[column]))));
  return { header, rows, total: body.length, numeric };
}

export function isRacelineCsv(header) {
  const names = header.map((name) => name.toLowerCase());
  return names.includes('x_m') && names.includes('y_m');
}

// --- Architecture diagram layout -------------------------------------------------------------------------------------

export const DIAGRAM = { node: { width: 188, height: 76 }, gapX: 96, gapY: 28, padX: 20, headerHeight: 34, padBottom: 24, lift: 46 };

export function layoutArchitecture({ lanes, nodes, edges }, metrics = DIAGRAM) {
  const { node, gapX, gapY, padX, headerHeight, padBottom, lift } = metrics;
  const laneIndex = new Map(lanes.map((lane, index) => [lane.id, index]));
  const rows = new Map(lanes.map((lane) => [lane.id, 0]));
  const placed = nodes.map((item) => {
    const column = laneIndex.get(item.lane);
    const row = rows.get(item.lane);
    rows.set(item.lane, row + 1);
    return { ...item, column, row, x: padX + column * (node.width + gapX), y: headerHeight + lift + row * (node.height + gapY), width: node.width, height: node.height };
  });
  const byId = new Map(placed.map((item) => [item.id, item]));
  const deepest = Math.max(1, ...rows.values());
  const width = padX * 2 + lanes.length * node.width + (lanes.length - 1) * gapX;
  const height = headerHeight + lift + deepest * node.height + (deepest - 1) * gapY + padBottom;
  const laneBoxes = lanes.map((lane, index) => ({ ...lane, x: padX + index * (node.width + gapX) - gapX / 4, width: node.width + gapX / 2, y: 0, height }));
  const used = new Map();
  const routed = edges.map((edge, order) => {
    const from = byId.get(edge.from);
    const to = byId.get(edge.to);
    const forward = to.column - from.column;
    let path;
    let anchor;
    if (forward > 0) {
      const start = { x: from.x + from.width, y: from.y + from.height / 2 };
      const end = { x: to.x, y: to.y + to.height / 2 };
      const reach = Math.max(36, (end.x - start.x) * 0.45);
      path = `M${start.x} ${start.y} C${start.x + reach} ${start.y} ${end.x - reach} ${end.y} ${end.x} ${end.y}`;
      anchor = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
    } else if (forward === 0) {
      const down = to.y > from.y;
      const start = { x: from.x + from.width / 2, y: down ? from.y + from.height : from.y };
      const end = { x: to.x + to.width / 2, y: down ? to.y : to.y + to.height };
      path = `M${start.x} ${start.y} L${end.x} ${end.y}`;
      anchor = { x: start.x, y: (start.y + end.y) / 2 };
    } else {
      const key = `${from.column}>${to.column}`;
      const slot = used.get(key) ?? 0;
      used.set(key, slot + 1);
      const offset = (slot - 0.5) * 36;
      const start = { x: from.x + from.width / 2 + offset, y: from.y };
      const end = { x: to.x + to.width / 2 + offset, y: to.y };
      const rise = lift + (from.column - to.column) * 8;
      path = `M${start.x} ${start.y} C${start.x} ${start.y - rise} ${end.x} ${end.y - rise} ${end.x} ${end.y}`;
      anchor = { x: (start.x + end.x) / 2, y: Math.min(start.y, end.y) - rise * 0.75 };
    }
    return { ...edge, id: `${edge.from}>${edge.to}#${order}`, path, anchor };
  });
  return { width, height, lanes: laneBoxes, nodes: placed, edges: routed };
}

export function connections(architecture, nodeId) {
  const incoming = architecture.edges.filter((edge) => edge.to === nodeId);
  const outgoing = architecture.edges.filter((edge) => edge.from === nodeId);
  const related = new Set([nodeId, ...incoming.map((edge) => edge.from), ...outgoing.map((edge) => edge.to)]);
  return { incoming, outgoing, related };
}
