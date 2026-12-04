import { h } from '../core/dom.js';
import { axes, chartCard, tip } from './chart.js';
import { seriesColor, speedRamp } from './colors.js';
import { extent, tickText } from './scale.js';

export function markChart({ title, unit, xLabel, xDomain, yDomain, xTicks, xTime, marks, references = [], signal, legend = [], rows, columns, strip = false, barBaseline = 0, note }) {
  const hidden = new Set();
  const legendNode = legend.length ? h('div', { class: 'chart-legend', 'aria-label': 'Chart legend' },
    legend.map(({ name, color }) => h('button', { type: 'button', 'aria-pressed': true,
      style: { '--series': `var(--s${color + 1})` },
      onclick: (event) => {
        hidden.has(name) ? hidden.delete(name) : hidden.add(name);
        event.currentTarget.setAttribute('aria-pressed', String(!hidden.has(name)));
        chart.redraw();
      },
    }, name))) : null;
  let hits = [], focused = -1;
  const chart = chartCard({
    title, unit, signal, note, legend: legendNode, status: marks.length ? null : 'No samples in this selection.',
    headerDetail: references.length ? h('div', { class: 'chart-references secondary' },
      references.map(({ label }) => h('span', null, label))) : null,
    rows: rows ?? marks.map((mark) => ({ label: mark.label, x: mark.x, value: mark.value })),
    columns: columns ?? [{ key: 'label', label: 'Sample' }, { key: 'x', label: xLabel || 'X', render: tickText },
      { key: 'value', label: unit || 'Value', render: tickText }],
    draw(ctx, width, height, style, theme) {
      hits = [];
      const { x, y, box } = axes(ctx, width, height, style, xDomain, yDomain, { xLabel, xTicks, xTime });
      if (strip) ctx.clearRect(0, 0, box.l - 1, box.b + 1);
      const baseline = y(barBaseline);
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
        const top = mark.shape === 'cell' ? box.t + 5 : Math.min(baseline - 1, Math.max(box.t, y(mark.value)));
        const height = Math.max(1, baseline - top);
        const clipped = mark.value > yDomain[1];
        const radius = clipped ? 0 : Math.min(4, width / 2, height);
        ctx.beginPath(); ctx.roundRect(left, top, width, height, mark.shape === 'cell' ? 0 : [radius, radius, 0, 0]); ctx.fill();
        if (clipped) {
          const center = left + width / 2, half = Math.min(6, width / 2);
          ctx.strokeStyle = style.getPropertyValue('--surface');
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(center - half, top + 8); ctx.lineTo(center, top + 5); ctx.lineTo(center + half, top + 8);
          ctx.stroke();
        }
        hits.push({ mark, x: left, y: top, w: width, h: height });
      }
      for (const reference of references) {
        if (!Number.isFinite(reference.value)) continue;
        const py = y(reference.value);
        ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(box.l, py); ctx.lineTo(box.r, py);
        ctx.strokeStyle = style.getPropertyValue('--surface'); ctx.lineWidth = 3; ctx.stroke();
        ctx.strokeStyle = style.getPropertyValue('--text-2'); ctx.lineWidth = 1; ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = style.getPropertyValue('--text');
      ctx.textAlign = 'center';
      for (const { mark, x: left, y: top, w } of hits) {
        if (!mark.valueLabel) continue;
        const half = ctx.measureText(mark.valueLabel).width / 2;
        if (half * 2 > w && mark.value <= yDomain[1]) continue;
        const center = Math.max(half, Math.min(width - half, left + w / 2));
        ctx.fillText(mark.valueLabel, center, top - 8);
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

export function valueDomain(marks, references = []) {
  const [, hi] = extent([0, ...marks.map((mark) => mark.value), ...references.map((ref) => ref.value)]);
  return [0, Math.max(1, hi * 1.12)];
}
