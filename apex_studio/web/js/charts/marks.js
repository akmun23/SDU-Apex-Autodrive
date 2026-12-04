import { h } from '../core/dom.js';
import { axes, chartCard, tip } from './chart.js';
import { seriesColor, speedRamp } from './colors.js';
import { durationText, extent, tickText } from './scale.js';

export function markChart({ title, unit, xLabel, xDomain, yDomain, xTicks, xTime, marks, references = [], signal, legend = [], rows, columns, strip = false, barBaseline = 0, note }) {
  const hidden = new Set();
  const legendNode = legend.length ? h('div', { class: 'chart-legend', 'aria-label': 'Chart legend' },
    legend.map(({ name, color, value }) => h('button', { type: 'button', 'aria-pressed': true,
      style: { '--series': value == null ? `var(--s${color + 1})` : speedRamp(value) },
      onclick: (event) => {
        hidden.has(name) ? hidden.delete(name) : hidden.add(name);
        event.currentTarget.setAttribute('aria-pressed', String(!hidden.has(name)));
        chart.redraw();
      },
    }, name))) : null;
  let hits = [], focused = -1;
  const chart = chartCard({
    title, unit, signal, note, legend: legendNode, status: marks.length ? null : 'No samples in this selection.',
    rows: rows ?? marks.map((mark) => ({ label: mark.label, x: mark.x, value: mark.value })),
    columns: columns ?? [{ key: 'label', label: 'Sample' }, { key: 'x', label: xLabel || 'X', render: tickText },
      { key: 'value', label: unit || 'Value', render: tickText }],
    draw(ctx, width, height, style, theme) {
      hits = [];
      const { x, y, box } = axes(ctx, width, height, style, xDomain, yDomain, { xLabel, xTicks, xTime });
      if (strip) ctx.clearRect(0, 0, box.l - 1, box.b + 1);
      const baseline = y(barBaseline);
      if (legendNode) {
        [...legendNode.children].forEach((el, i) => {
          if (legend[i].value != null) el.style.setProperty('--series', speedRamp(legend[i].value, theme));
        });
      }
      for (const mark of marks) {
        if (hidden.has(mark.group)) continue;
        ctx.fillStyle = mark.magnitude != null ? speedRamp(mark.magnitude, theme)
          : mark.color == null ? style.getPropertyValue('--text-3') : seriesColor(mark.color, style);
        if (mark.shape === 'dot') {
          const px = x(mark.x), py = y(mark.value);
          ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill();
          hits.push({ mark, x: px - 8, y: py - 8, w: 16, h: 16 });
          continue;
        }
        const left = x(mark.from) + 1, width = Math.max(1, x(mark.to) - x(mark.from) - 2);
        const top = mark.shape === 'cell' ? box.t + 5 : y(mark.value);
        const height = Math.max(1, baseline - top);
        const radius = Math.min(4, width / 2, height);
        ctx.beginPath(); ctx.roundRect(left, top, width, height, mark.shape === 'cell' ? 0 : [radius, radius, 0, 0]); ctx.fill();
        if (mark.valueLabel) {
          ctx.fillStyle = style.getPropertyValue('--text');
          ctx.textAlign = 'center';
          if (ctx.measureText(mark.valueLabel).width <= width) ctx.fillText(mark.valueLabel, left + width / 2, top - 8);
        }
        hits.push({ mark, x: left, y: top, w: width, h: height });
      }
      for (const reference of references) {
        if (!Number.isFinite(reference.value)) continue;
        const py = y(reference.value);
        ctx.strokeStyle = style.getPropertyValue('--text-3');
        ctx.fillStyle = style.getPropertyValue('--text-2');
        ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(box.l, py); ctx.lineTo(box.r, py); ctx.stroke(); ctx.setLineDash([]);
        ctx.textAlign = 'right'; ctx.fillText(reference.label, box.r - 5, py - 8);
      }
    },
    onPointer(kind, event, tooltip) {
      if (kind === 'leave') tooltip.hidden = true;
      if (kind !== 'move') return;
      const hit = hits.find((item) => event.offsetX >= item.x && event.offsetX <= item.x + item.w
        && event.offsetY >= item.y && event.offsetY <= item.y + item.h);
      if (hit) show(tooltip, hit);
      else tooltip.hidden = true;
    },
    onKey(event, tooltip) {
      if (event.key === 'Escape') tooltip.hidden = true;
      if (!hits.length || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      focused = Math.max(0, Math.min(hits.length - 1, focused + (event.key === 'ArrowRight' ? 1 : -1)));
      show(tooltip, hits[focused]);
    },
  });
  function show(tooltip, { mark, x, y }) {
    tip(tooltip, x, y, mark.label, [mark.detail || `${tickText(mark.value)} ${unit ?? ''}`]);
  }
  return chart;
}

export function intervalTicks(domain, time) {
  return domain.map((value) => [value, (time ? durationText : tickText)(value)]);
}

export function valueDomain(marks, references = []) {
  const [, hi] = extent([0, ...marks.map((mark) => mark.value), ...references.map((ref) => ref.value)]);
  return [0, Math.max(1, hi * 1.12)];
}
