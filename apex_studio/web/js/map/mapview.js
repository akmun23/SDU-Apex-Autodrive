import { h } from '../core/dom.js';
import { formatNumber } from '../core/format.js';
import { observeCanvas, tip } from '../charts/chart.js';
import { seriesColor, speedRamp } from '../charts/colors.js';
import { extent, finiteRange, tickText } from '../charts/scale.js';
import { fitBounds, pixelToWorld, project, trackViewport, unproject, zoomAt } from './transform.js';

export function mapView({ map, layers = [], markers = [], signal, imageUrl, title = 'Track map', cropToTrack = false }) {
  let image, imageKey, camera, drag, width, height;
  const viewport = cropToTrack ? trackViewport(layers) : null;
  const rotation = viewport?.rotated ? Math.PI / 2 : 0;
  const tooltip = h('div', { class: 'chart-tooltip', hidden: true, role: 'status' });
  const canvas = h('canvas', { class: viewport ? 'map-canvas map-crop' : 'map-canvas',
    style: viewport ? { aspectRatio: viewport.aspectRatio } : null,
    tabindex: 0, 'aria-label': `${title}. Arrow keys pan. Plus and minus zoom.`,
    onpointerdown: (event) => {
      if (!camera || event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      drag = [event.offsetX, event.offsetY];
    },
    onpointermove: (event) => {
      if (!camera) return;
      if (drag) {
        pan(event.offsetX - drag[0], event.offsetY - drag[1]);
        drag = [event.offsetX, event.offsetY];
        tooltip.hidden = true;
      } else {
        const [u, v] = unproject(event.offsetX, event.offsetY, camera, width, height);
        const [x, y] = rotation ? [v, -u] : [u, v];
        let closest, distance = 14 / camera.scale;
        for (const layer of layers) {
          for (let i = 0; i < layer.x.length; i++) {
            const gap = Math.hypot(x - layer.x[i], y - layer.y[i]);
            if (gap <= distance) {
              distance = gap; closest = { layer, i };
            }
          }
        }
        if (closest) {
          const { layer, i } = closest;
          tip(tooltip, event.offsetX, event.offsetY, layer.name ?? 'Track',
            [`x ${tickText(layer.x[i])} m · y ${tickText(layer.y[i])} m`,
              ...(Number.isFinite(layer.values?.[i]) ? [`${tickText(layer.values[i])} ${layer.unit ?? ''}`] : [])]);
        } else tooltip.hidden = true;
      }
    },
    onpointerleave: () => { tooltip.hidden = true; },
    onpointerup: () => { drag = null; },
    onpointercancel: () => { drag = null; },
    onkeydown: (event) => {
      const shifts = { ArrowLeft: [28, 0], ArrowRight: [-28, 0], ArrowUp: [0, 28], ArrowDown: [0, -28] };
      if (shifts[event.key]) pan(...shifts[event.key]);
      else if (['+', '='].includes(event.key)) zoom(1.25);
      else if (event.key === '-') zoom(0.8);
      else if (event.key === 'Home') fit();
      else return;
      event.preventDefault();
    },
  });
  canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    zoom(Math.exp(-Math.max(-100, Math.min(100, event.deltaY)) / 250), [event.offsetX, event.offsetY]);
  }, { passive: false });
  const control = (label, text, onclick) => h('button', { type: 'button', class: 'button button-small', 'aria-label': label, onclick }, text);
  const legends = h('div', { class: 'map-legend' });
  const el = h('section', { class: 'surface map-card' },
    h('header', { class: 'chart-heading' }, h('h3', null, title),
      h('div', { class: 'map-controls' }, control('Zoom in', '+', () => zoom(1.25)),
        control('Zoom out', '−', () => zoom(0.8)), control('Fit to track', 'Fit to track', fit))),
    h('div', { class: 'chart-plot' }, canvas, tooltip), legends);
  function fit() { camera = undefined; graphics.redraw(); }
  function pan(dx, dy) {
    if (!camera) return;
    camera = { ...camera, x: camera.x - dx / camera.scale, y: camera.y + dy / camera.scale };
    graphics.redraw();
  }
  function zoom(factor, cursor = [width / 2, height / 2]) {
    if (!camera) return;
    camera = zoomAt(camera, factor, cursor, width, height);
    graphics.redraw();
  }
  function load() {
    if (!map) return;
    const theme = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
    const key = imageUrl?.(theme) ?? `/api/maps/${encodeURIComponent(map.id)}/image?theme=${theme}`;
    if (imageKey === key) return;
    imageKey = key;
    const next = new Image();
    next.onload = () => { if (!signal?.aborted && imageKey === key) { image = next; graphics.redraw(); } };
    next.onerror = () => { if (imageKey === key) { image = null; graphics.redraw(); } };
    next.src = key;
  }
  function legend(theme) {
    legends.replaceChildren(...layers.map((layer) => {
      const domain = layer.values && finiteRange(layer.values);
      if (!domain) {
        return h('span', { class: 'map-series' }, h('i', { style: {
          background: `var(--s${(layer.color ?? 0) + 1})`, opacity: layer.opacity ?? 1,
        } }), layer.name);
      }
      const [lo, hi] = layer.domain ?? domain;
      const stops = Array.from({ length: 11 }, (_, i) => speedRamp(i / 10, theme)).join(', ');
      const reading = (value) => `${formatNumber(value, 2)}${layer.unit ? '\u2009' + layer.unit : ''}`;
      return h('span', { class: 'map-series map-ramp-series', title: layer.domainNote },
        h('span', null, layer.name),
        h('span', { class: 'map-ramp-scale' }, h('span', null, reading(lo)),
          h('i', { class: 'map-ramp', style: { background: `linear-gradient(90deg, ${stops})` } }),
          h('span', null, reading(hi))));
    }));
  }
  let legendLayers, legendTheme, segmentColors;
  const graphics = observeCanvas(canvas, (ctx, w, h, style, theme) => {
    if (camera && viewport && width !== w) camera.scale *= w / width;
    width = w; height = h;
    if (legendLayers !== layers || legendTheme !== theme) {
      legend(theme);
      legendLayers = layers;
      legendTheme = theme;
      segmentColors = layers.map((layer) => {
        if (!layer.values) return null;
        const range = layer.domain ?? finiteRange(layer.values);
        if (!range) return null;
        const [lo, hi] = range;
        return layer.values.map((value) => Number.isFinite(value) ? speedRamp(lo === hi ? 0.5 : (value - lo) / (hi - lo), theme) : null);
      });
    }
    if (!camera && viewport) camera = fitBounds(viewport.bounds, width, height, 0);
    else if (!camera) {
      const corners = map && [[0, 0], [0, map.height_px], [map.width_px, 0], [map.width_px, map.height_px]]
        .map(([px, py]) => pixelToWorld(px, py, map));
      const data = layers.filter((layer) => layer.x.length);
      const [minX, maxX] = extent(...(data.length ? data.map((layer) => layer.x) : [corners?.map(([x]) => x) ?? []]));
      const [minY, maxY] = extent(...(data.length ? data.map((layer) => layer.y) : [corners?.map(([, y]) => y) ?? []]));
      camera = fitBounds([minX, minY, maxX, maxY], width, height);
    }
    const at = rotation ? (x, y) => project(-y, x, camera, width, height)
      : (x, y) => project(x, y, camera, width, height);
    if (image && map) {
      const [x, y] = at(...pixelToWorld(0, 0, map));
      ctx.save(); ctx.translate(x, y); ctx.rotate(-map.origin[2] - rotation); ctx.imageSmoothingEnabled = false;
      ctx.drawImage(image, 0, 0, map.width_px * map.resolution * camera.scale, map.height_px * map.resolution * camera.scale);
      ctx.restore();
    }
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    for (const [position, layer] of layers.entries()) {
      ctx.globalAlpha = layer.opacity ?? 1;
      ctx.lineWidth = layer.width ?? 2;
      const fallback = seriesColor(layer.color ?? 0, style), colors = segmentColors[position];
      let color, continuing = false;
      for (let i = 1; i < layer.x.length; i++) {
        if (![layer.x[i - 1], layer.y[i - 1], layer.x[i], layer.y[i]].every(Number.isFinite) || layer.breakAt?.[i]) {
          continuing = false;
          continue;
        }
        const next = colors?.[i] ?? fallback;
        if (next !== color) {
          if (color) ctx.stroke();
          ctx.strokeStyle = color = next;
          ctx.beginPath();
          continuing = false;
        }
        if (!continuing) ctx.moveTo(...at(layer.x[i - 1], layer.y[i - 1]));
        ctx.lineTo(...at(layer.x[i], layer.y[i]));
        continuing = true;
      }
      if (color) ctx.stroke();
    }
    ctx.globalAlpha = 1;
    for (const marker of markers) {
      if (!Number.isFinite(marker.x) || !Number.isFinite(marker.y)) continue;
      const [x, y] = at(marker.x, marker.y);
      ctx.save(); ctx.translate(x, y);
      ctx.fillStyle = style.getPropertyValue(marker.kind === 'failure' ? '--bad' : marker.kind === 'car' ? '--accent' : '--text');
      ctx.strokeStyle = style.getPropertyValue('--surface'); ctx.lineWidth = 2;
      ctx.beginPath();
      if (marker.kind === 'car') {
        ctx.rotate(-(marker.yaw ?? 0) - rotation); ctx.moveTo(9, 0); ctx.lineTo(-6, -5); ctx.lineTo(-6, 5); ctx.closePath();
      } else ctx.arc(0, 0, marker.kind === 'failure' ? 7 : 5, 0, 2 * Math.PI);
      ctx.fill(); ctx.stroke(); ctx.restore();
      if (marker.label) {
        ctx.font = '12px system-ui'; ctx.fillStyle = style.getPropertyValue('--text'); ctx.fillText(marker.label, x + 9, y - 9);
      }
    }
  }, signal, load);
  load();
  return { el, destroy: graphics.destroy, fit,
    setLayers(next) { layers = next; graphics.redraw(); },
    setMarkers(next) { markers = next; graphics.redraw(); } };
}
