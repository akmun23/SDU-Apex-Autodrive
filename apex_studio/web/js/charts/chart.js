import { h } from '../core/dom.js';
import { table } from '../ui/table.js';
import { decimate, nearestIndex } from './decimate.js';
import { durationText, durationTicks, extent, finiteRange, linear, niceTicks, tickText } from './scale.js';
import { lapRamp, seriesColor } from './colors.js';

export function observeCanvas(canvas, draw, signal, onTheme) {
  const root = document.documentElement;
  const context = canvas.getContext('2d');
  let frame;
  function redraw() {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const { width, height } = canvas.getBoundingClientRect();
      if (!width || !height || !context) return;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.round(width * dpr), h = Math.round(height * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      context.clearRect(0, 0, width, height);
      const style = getComputedStyle(root);
      draw(context, width, height, style, root.dataset.theme === 'light' ? 'light' : 'dark');
    });
  }
  const size = new ResizeObserver(redraw);
  const theme = new MutationObserver(() => { onTheme?.(); redraw(); });
  size.observe(canvas);
  theme.observe(root, { attributes: true, attributeFilter: ['data-theme'] });
  const destroy = () => { size.disconnect(); theme.disconnect(); cancelAnimationFrame(frame); };
  signal?.addEventListener('abort', destroy, { once: true });
  redraw();
  return { redraw, destroy };
}

export function chartCard({ title, unit, headerDetail, rows = [], columns = [], legend, note, status, signal, draw, onPointer, onKey, onTheme }) {
  const tooltip = h('div', { class: 'chart-tooltip', hidden: true, role: 'status' });
  const canvas = h('canvas', { class: 'chart-canvas', tabindex: 0, 'aria-label': title,
    onpointermove: (event) => onPointer?.('move', event, tooltip),
    onpointerleave: (event) => onPointer?.('leave', event, tooltip),
    onpointerdown: (event) => onPointer?.('down', event, tooltip),
    onpointerup: (event) => onPointer?.('up', event, tooltip),
    onpointercancel: (event) => onPointer?.('cancel', event, tooltip),
    ondblclick: (event) => onPointer?.('reset', event, tooltip),
    onkeydown: (event) => onKey?.(event, tooltip),
  });
  const panel = h('div', { class: 'chart-table', hidden: true });
  const toggle = h('button', { type: 'button', class: 'button button-ghost button-small', 'aria-expanded': false,
    onclick: () => {
      panel.hidden = !panel.hidden;
      toggle.setAttribute('aria-expanded', String(!panel.hidden));
      if (!panel.hidden && !panel.childNodes.length) {
        let start = 0;
        const more = h('button', { class: 'button', type: 'button', onclick: append }, 'Show more rows');
        function append() {
          panel.insertBefore(table({ rows: rows.slice(start, start + 500), columns, sort: false }),
            more.parentNode === panel ? more : null);
          start += 500;
          if (start >= rows.length) more.remove();
        }
        append();
        if (start < rows.length) panel.append(more);
      }
    },
  }, 'Table');
  const el = h('section', { class: 'surface chart-card' },
    h('header', { class: 'chart-heading' }, h('h3', null, title),
      headerDetail ?? (unit ? h('span', { class: 'secondary' }, unit) : null), toggle),
    legend, note, status ? h('p', { class: 'chart-empty secondary', role: 'status' }, status)
      : h('div', { class: 'chart-plot' }, canvas, tooltip), panel);
  const graphics = status ? { redraw() {}, destroy() {} } : observeCanvas(canvas, draw, signal, onTheme);
  return { el, canvas, tooltip, ...graphics };
}

export function tip(tooltip, x, y, title, lines) {
  tooltip.hidden = lines.length === 0;
  if (tooltip.hidden) return;
  tooltip.replaceChildren(h('strong', null, title), ...lines.map((line) => h('div', null, line)));
  const area = tooltip.parentElement;
  tooltip.style.left = `${Math.max(4, Math.min(x + 13, area.clientWidth - tooltip.offsetWidth - 4))}px`;
  tooltip.style.top = `${Math.max(4, Math.min(y + 12, area.clientHeight - tooltip.offsetHeight - 4))}px`;
}

export function axes(ctx, width, height, style, xDomain, yDomain, { xTime = false, xLabel, right = 18, xTicks } = {}) {
  const box = { l: 56, t: 15, r: Math.max(60, width - right), b: height - (xLabel ? 42 : 27) };
  const x = linear(xDomain, [box.l, box.r]), y = linear(yDomain, [box.b, box.t]);
  ctx.font = '12px system-ui';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  ctx.fillStyle = style.getPropertyValue('--text-2');
  ctx.strokeStyle = style.getPropertyValue('--line-soft');
  ctx.lineWidth = 1;
  for (const value of niceTicks(yDomain, height < 220 ? 4 : 5)) {
    const py = Math.round(y(value)) + 0.5;
    ctx.beginPath(); ctx.moveTo(box.l, py); ctx.lineTo(box.r, py); ctx.stroke();
    ctx.fillText(tickText(value), box.l - 9, py);
  }
  ctx.textAlign = 'center';
  const ticks = xTicks ?? (xTime ? durationTicks(xDomain, Math.max(2, width / 100))
    : niceTicks(xDomain, Math.max(2, width / 100))).map((value) => [value, (xTime ? durationText : tickText)(value)]);
  for (const [value, label] of ticks) ctx.fillText(label, x(value), box.b + 13);
  if (xLabel) ctx.fillText(xLabel, (box.l + box.r) / 2, height - 8);
  ctx.strokeStyle = style.getPropertyValue('--line');
  ctx.beginPath(); ctx.moveTo(box.l, box.t); ctx.lineTo(box.l, box.b); ctx.lineTo(box.r, box.b); ctx.stroke();
  return { box, x, y };
}

function trace(ctx, series, plot, ceiling = Infinity) {
  const { x, y } = plot;
  const picked = decimate(series.x, series.y, x);
  if (series.mode === 'points') {
    ctx.beginPath();
    for (const i of picked) {
      if (!Number.isFinite(series.x[i]) || !Number.isFinite(series.y[i]) || series.y[i] > ceiling) continue;
      const px = x(series.x[i]), py = y(series.y[i]);
      ctx.moveTo(px + 2.5, py); ctx.arc(px, py, 2.5, 0, 2 * Math.PI);
    }
    ctx.fill();
    return;
  }
  let contiguous = [];
  function segment() {
    if (!contiguous.length) return;
    const first = contiguous[0], last = contiguous.at(-1);
    ctx.beginPath(); ctx.moveTo(x(series.x[first]), y(series.y[first]));
    let lastY = series.y[first];
    for (const i of contiguous.slice(1)) {
      if (series.mode === 'step') ctx.lineTo(x(series.x[i]), y(lastY));
      lastY = series.y[i];
      ctx.lineTo(x(series.x[i]), y(lastY));
    }
    if (series.mode === 'area') {
      ctx.lineTo(x(series.x[last]), plot.box.b);
      ctx.lineTo(x(series.x[first]), plot.box.b);
      ctx.closePath();
      ctx.save(); ctx.globalAlpha = 0.22; ctx.fill(); ctx.restore();
    }
    if (first === last) {
      ctx.beginPath(); ctx.arc(x(series.x[first]), y(series.y[first]), 4, 0, 2 * Math.PI); ctx.fill();
    } else ctx.stroke();
    contiguous = [];
  }
  for (const i of picked) {
    if (Number.isFinite(series.x[i]) && Number.isFinite(series.y[i]) && series.y[i] <= ceiling) contiguous.push(i);
    else segment();
  }
  segment();
}

export function lineChart({ title, unit, series, xLabel, xTime, bands = [], regions = [], references = [], markers = [], signal, status, yCeiling }) {
  const hidden = new Set(), listeners = new Set();
  const names = [...new Map(series.map((row) => [row.name, row])).values()];
  const label = (item) => item.label ?? item.name;
  const paintColor = (item, style, theme) => item.muted ? style.getPropertyValue('--text-3').trim()
    : item.ramp != null ? lapRamp(item.ramp, theme) : seriesColor(item.color ?? 0, style);
  const dataset = series.flatMap(({ name, x, y, group }) => x.map((value, i) =>
    ({ series: name, group, x: value, y: y[i] })));
  const tableColumns = [{ key: 'series', label: 'Series' },
    ...(series.some((row) => row.group) ? [{ key: 'group', label: 'Group' }] : []),
    { key: 'x', label: xLabel || 'X', numeric: true, render: tickText },
    { key: 'y', label: unit || 'Value', numeric: true, render: tickText }];
  const legend = names.length > 1 ? h('div', { class: 'chart-legend', 'aria-label': 'Chart series' },
    names.map((item) => h('button', { type: 'button', 'aria-pressed': true,
      class: item.dash ? 'chart-series-dashed' : null, onclick: (event) => {
        const { name } = item;
        if (hidden.has(name)) hidden.delete(name);
        else hidden.add(name);
        event.currentTarget.setAttribute('aria-pressed', String(!hidden.has(name)));
        chart.redraw();
      },
    }, label(item)))) : null;
  function updateLegend() {
    if (!legend) return;
    const root = document.documentElement;
    const style = getComputedStyle(root);
    names.forEach((item, index) => legend.children[index].style.setProperty('--series', paintColor(item, style, root.dataset.theme)));
  }
  const note = yCeiling == null ? null : h('p', { class: 'chart-note secondary' });
  function updateCeilingNote() {
    if (!note) return;
    note.hidden = yCeiling == null;
    note.textContent = yCeiling == null ? '' : `Axis capped at ${tickText(yCeiling)} ${unit} · ▲ Above scale`;
  }
  let plot, drag, cursor, local, domain, highlight, clipped = [];
  const full = extent(...series.map((item) => item.x));
  const spans = new Map(series.map((item) => [item, finiteRange(item.x)]));
  function sampleIndex(item, value) {
    const span = spans.get(item);
    if (!span || value < span[0] || value > span[1]) return -1;
    const i = nearestIndex(item.x, value);
    return item.mode === 'step' && item.x[i] > value ? i - 1 : i;
  }
  const aboveScale = (value) => yCeiling != null && value > yCeiling;
  const paint = (ctx, width, height, style, theme) => {
    const shown = series.filter((item) => !hidden.has(item.name));
    const visibleY = shown.map(({ x, y }) => domain ? y.filter((_, i) => x[i] >= domain[0] && x[i] <= domain[1]) : y);
    const yDomain = extent(...visibleY, bands.flatMap((band) => [band.from, band.to]), references.map((ref) => ref.value));
    const lo = yCeiling == null ? yDomain[0] : Math.min(yDomain[0], yCeiling * 0.9);
    const hi = yCeiling ?? yDomain[1];
    const pad = (hi - lo) * 0.08;
    plot = axes(ctx, width, height, style, domain ?? full, [lo - pad, yCeiling ?? hi + pad],
      { xLabel, xTime, right: width > 380 && names.length <= 4 ? 82 : 18 });
    const { box, x, y } = plot;
    clipped = [];
    ctx.save(); ctx.beginPath(); ctx.rect(box.l, box.t, box.r - box.l, box.b - box.t); ctx.clip();
    ctx.fillStyle = style.getPropertyValue('--surface-3');
    for (const [from, to] of regions) ctx.fillRect(x(from), box.t, x(to) - x(from), box.b - box.t);
    if (highlight) {
      ctx.fillStyle = style.getPropertyValue('--accent-soft');
      for (const [from, to] of highlight.regions) ctx.fillRect(x(from), box.t, x(to) - x(from), box.b - box.t);
      ctx.strokeStyle = style.getPropertyValue('--accent'); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x(highlight.x), box.t); ctx.lineTo(x(highlight.x), box.b); ctx.stroke();
    }
    for (const band of bands) {
      ctx.fillStyle = style.getPropertyValue('--accent-soft');
      ctx.fillRect(box.l, y(band.to), box.r - box.l, y(band.from) - y(band.to));
    }
    ctx.lineWidth = 1;
    for (const ref of references) {
      ctx.strokeStyle = style.getPropertyValue('--text-3');
      ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(box.l, y(ref.value)); ctx.lineTo(box.r, y(ref.value)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = style.getPropertyValue('--text-2'); ctx.textAlign = 'right';
      ctx.fillText(ref.label ?? '', box.r - 5, y(ref.value) - 8);
    }
    for (const item of [...shown].sort((a, b) => (a.width ?? 2) - (b.width ?? 2))) {
      ctx.lineWidth = item.width ?? 2;
      ctx.setLineDash(item.dash ? [5, 4] : []);
      ctx.strokeStyle = ctx.fillStyle = paintColor(item, style, theme);
      trace(ctx, item, plot, yCeiling);
      if (yCeiling != null) {
        item.y.forEach((value, i) => {
          if (!aboveScale(value) || !Number.isFinite(item.x[i])) return;
          const sampleX = x(item.x[i]);
          if (sampleX < box.l || sampleX > box.r) return;
          const px = Math.max(box.l + 4, Math.min(box.r - 4, sampleX));
          clipped.push({ px, value: item.x[i] });
          ctx.beginPath(); ctx.moveTo(px, box.t); ctx.lineTo(px + 4, box.t + 8);
          ctx.lineTo(px - 4, box.t + 8); ctx.closePath(); ctx.fill();
        });
      }
    }
    ctx.setLineDash([]);
    for (const mark of markers) {
      ctx.fillStyle = style.getPropertyValue('--text');
      ctx.beginPath(); ctx.arc(x(mark.x), y(mark.y), 4, 0, 2 * Math.PI); ctx.fill();
    }
    if (Number.isFinite(cursor) && x(cursor) >= box.l && x(cursor) <= box.r) {
      ctx.strokeStyle = style.getPropertyValue('--text-3'); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x(cursor), box.t); ctx.lineTo(x(cursor), box.b); ctx.stroke();
      for (const item of shown) {
        const i = sampleIndex(item, cursor);
        if (!Number.isFinite(item.y[i]) || aboveScale(item.y[i])) continue;
        ctx.fillStyle = paintColor(item, style, theme);
        ctx.beginPath(); ctx.arc(x(item.x[i]), y(item.y[i]), 4, 0, 2 * Math.PI); ctx.fill();
      }
    }
    if (drag && local) {
      ctx.fillStyle = style.getPropertyValue('--accent-soft');
      ctx.fillRect(Math.min(drag, local.x), box.t, Math.abs(drag - local.x), box.b - box.t);
    }
    ctx.restore();
    if (shown.length && names.length <= 4 && width > 380) {
      const ends = [...new Map(shown.map((item) => [item.name, item])).values()].map((item) => {
        const i = item.y.findLastIndex((value, index) => Number.isFinite(value) && item.x[index] >= x.invert(box.l) && item.x[index] <= x.invert(box.r));
        return i < 0 ? null : [label(item), y(Math.min(item.y[i], yCeiling ?? Infinity))];
      }).filter(Boolean).sort((a, b) => a[1] - b[1]);
      ctx.fillStyle = style.getPropertyValue('--text-2'); ctx.textAlign = 'left';
      let baseline = box.t - 13;
      for (const [name, py] of ends) {
        baseline = Math.max(baseline + 13, Math.min(py, box.b - (ends.length - 1) * 13));
        ctx.fillText(name, box.r + 5, baseline, 72);
      }
    }
  };

  function move(value, tooltip, px, py) {
    cursor = value;
    listeners.forEach((listener) => listener(value));
    chart.redraw();
    if (!Number.isFinite(value)) {
      tooltip.hidden = true;
      return;
    }
    const samples = new Map();
    for (const item of series) {
      if (hidden.has(item.name)) continue;
      const i = sampleIndex(item, value);
      if (i < 0 || !Number.isFinite(item.y[i])) continue;
      const current = samples.get(item.name);
      const gap = Math.abs(item.x[i] - value);
      if (!current || gap < current.gap) samples.set(item.name, { gap, value: item.y[i], group: item.group });
    }
    tip(tooltip, px, py, `${xLabel ? xLabel + ' · ' : ''}${tickText(value)}`,
      [...samples].map(([name, row]) => `${name}${row.group ? ' · ' + row.group : ''}  ${tickText(row.value)} ${unit ?? ''}${aboveScale(row.value) ? ' · Above scale' : ''}`));
  }
  const chart = chartCard({
    title, unit, rows: dataset, columns: tableColumns, legend, note, signal, draw: paint, onTheme: updateLegend,
    status: status ?? (series.some((item) => item.y.some(Number.isFinite)) ? null : 'No samples in this selection.'),
    onPointer(kind, event, tooltip) {
      if (!plot) return;
      const { box, x } = plot;
      const position = Math.max(box.l, Math.min(box.r, event.offsetX));
      if (kind === 'reset') { domain = undefined; chart.redraw(); return; }
      if (kind === 'down' && event.button === 0) { drag = position; chart.canvas.setPointerCapture(event.pointerId); }
      if (kind === 'up' || kind === 'cancel') {
        if (kind === 'up' && drag && Math.abs(position - drag) > 8) domain = [x.invert(Math.min(position, drag)), x.invert(Math.max(position, drag))];
        drag = undefined; chart.redraw();
      }
      if (kind === 'leave') { local = undefined; move(null, tooltip, 0, 0); }
      if (kind === 'move') {
        local = { x: position, y: event.offsetY };
        const hit = local.y >= box.t - 4 && local.y <= box.t + 10
          ? clipped.reduce((best, point) => Math.abs(point.px - position) < Math.abs(best.px - position) ? point : best,
            { px: position + 7, value: x.invert(position) })
          : null;
        move(hit?.value ?? x.invert(position), tooltip, local.x, local.y);
      }
    },
    onKey(event, tooltip) {
      if (!plot) return;
      if (event.key === 'Escape' || event.key === 'Home') {
        domain = undefined; move(null, tooltip, 0, 0);
      } else if (['ArrowLeft', 'ArrowRight'].includes(event.key)) {
        const span = domain ?? full;
        const value = Math.max(span[0], Math.min(span[1], (cursor ?? span[0]) +
          (event.key === 'ArrowRight' ? 1 : -1) * (span[1] - span[0]) / 40));
        event.preventDefault();
        move(value, tooltip, plot.x(value), plot.box.t);
      }
    },
  });
  updateLegend();
  updateCeilingNote();
  return { ...chart, setCursor(x) { cursor = x; chart.redraw(); },
    setHighlight(value) { highlight = value; chart.redraw(); },
    setYCeiling(value) { yCeiling = value; updateCeilingNote(); chart.redraw(); },
    onCursor(listener) { listeners.add(listener); return () => listeners.delete(listener); } };
}
