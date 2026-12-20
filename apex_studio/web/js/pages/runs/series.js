import { lapLabel } from '../../core/format.js';
import { pills } from './common.js';

export function statusBreakdown(counts) {
  const entries = Object.entries(counts ?? {}).filter(([, count]) => Number.isFinite(count) && count > 0)
    .sort(([a, first], [b, second]) => second - first || a.localeCompare(b));
  const total = entries.reduce((sum, [, count]) => sum + count, 0);
  return { entries, share: total ? 100 * entries[0][1] / total : null };
}

export function lapDisplay(change) {
  let mode = 'overlay';
  const el = pills('Lap display', [['overlay', 'Lap overlay'], ['continuous', 'Continuous']], mode,
    (value) => { mode = value; change(); });
  return {
    el,
    overlays(data, laps, lap = 'all') {
      return lap !== 'all' || mode === 'overlay' ? lapOverlay(data, laps, lap) : [];
    },
  };
}

export function bestLap(laps) {
  return laps.reduce((best, row) => !row.warmup && Number.isFinite(row.time_s) &&
    (!best || row.time_s < best.time_s) ? row : best, null)?.lap;
}

export function fromLapStart(x) {
  const start = x.find(Number.isFinite);
  return x.map((value) => Number.isFinite(value) ? value - start : null);
}

export function lapOverlay(data, laps, selected = 'all') {
  const best = bestLap(laps);
  const warmup = data.warmup_lap;
  const numbered = data.laps.filter(({ lap }) => lap > 0).sort((a, b) => a.lap - b.lap);
  const scored = numbered.filter(({ lap }) => lap !== warmup);
  const ramp = new Map(scored.map(({ lap }, index) => [lap, index / Math.max(1, scored.length - 1)]));
  const all = selected === 'all';
  return numbered.filter(({ lap }) => all || lap === Number(selected) || lap === best).map((row) => {
    const { lap } = row;
    const name = lapLabel(lap, warmup);
    return { ...row, name, x: fromLapStart(row.x), color: lap === best ? 0 : 1,
      label: lap === best ? `${name} · Best` : name,
      ramp: all ? ramp.get(lap) : undefined, muted: all && lap === warmup,
      dash: lap === warmup, width: lap === best ? 2.5 : 2 };
  });
}

export function startupCycle(data) {
  let first = Infinity;
  for (const { x, values } of data.laps) {
    const i = values.node_solve_ms.findIndex((value, i) => value > 0 && Number.isFinite(x[i]));
    if (i !== -1) first = Math.min(first, x[i]);
  }
  return Number.isFinite(first) ? first : null;
}

export function startupCeiling(series, startup) {
  if (startup == null) return undefined;
  let peak = -Infinity;
  const steady = [];
  for (const { x, y, cycleTime = x } of series) {
    y.forEach((value, i) => {
      if (!Number.isFinite(value) || !Number.isFinite(x[i])) return;
      if (cycleTime[i] === startup) peak = Math.max(peak, value);
      else steady.push(value);
    });
  }
  if (steady.length < 2) return undefined;
  steady.sort((a, b) => a - b);
  const position = (steady.length - 1) * 0.99;
  const index = Math.floor(position);
  const p99 = steady[index] + (steady[index + 1] - steady[index]) * (position - index);
  const ceiling = p99 * 1.25;
  return ceiling > 0 && peak > ceiling ? ceiling : undefined;
}
