export function pixelToWorld(px, py, { origin, height_px, resolution }) {
  const [x, y, yaw] = origin;
  const cos = Math.cos(yaw), sin = Math.sin(yaw);
  const u = px * resolution, v = (height_px - py) * resolution;
  return [x + cos * u - sin * v, y + sin * u + cos * v];
}

export function worldToPixel(wx, wy, { origin, height_px, resolution }) {
  const [x, y, yaw] = origin;
  const cos = Math.cos(yaw), sin = Math.sin(yaw);
  const u = wx - x, v = wy - y;
  return [(cos * u + sin * v) / resolution, height_px - (-sin * u + cos * v) / resolution];
}

export function fitBounds([minX, minY, maxX, maxY], width, height, padding = 24) {
  return {
    x: (minX + maxX) / 2, y: (minY + maxY) / 2,
    scale: Math.max(1e-6, Math.min(Math.max(1, width - 2 * padding) / Math.max(1, maxX - minX),
      Math.max(1, height - 2 * padding) / Math.max(1, maxY - minY))),
  };
}

export function trackViewport(layers, margin = 0.06) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const { x, y } of layers) {
    x.forEach((value, i) => {
      if (!Number.isFinite(value) || !Number.isFinite(y[i])) return;
      minX = Math.min(minX, value); maxX = Math.max(maxX, value);
      minY = Math.min(minY, y[i]); maxY = Math.max(maxY, y[i]);
    });
  }
  if (!Number.isFinite(minX)) return null;
  const width = Math.max(1, maxX - minX) * (1 + 2 * margin);
  const height = Math.max(1, maxY - minY) * (1 + 2 * margin);
  const centerX = (minX + maxX) / 2, centerY = (minY + maxY) / 2;
  const rotated = height > width;
  const [x, y, w, h] = rotated ? [-centerY, centerX, height, width] : [centerX, centerY, width, height];
  return { rotated, aspectRatio: w / h, bounds: [x - w / 2, y - h / 2, x + w / 2, y + h / 2] };
}

export function project(x, y, view, width, height) {
  return [width / 2 + (x - view.x) * view.scale, height / 2 - (y - view.y) * view.scale];
}

export function unproject(x, y, view, width, height) {
  return [view.x + (x - width / 2) / view.scale, view.y - (y - height / 2) / view.scale];
}

export function zoomAt(view, factor, cursor, width, height) {
  const [x, y] = unproject(...cursor, view, width, height);
  const scale = Math.min(2000, Math.max(0.1, view.scale * factor));
  return { x: x - (cursor[0] - width / 2) / scale, y: y + (cursor[1] - height / 2) / scale, scale };
}
