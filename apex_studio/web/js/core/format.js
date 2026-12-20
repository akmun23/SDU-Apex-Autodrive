const numberFormat = new Intl.NumberFormat('en', { maximumFractionDigits: 1 });

export function formatNumber(value, maximumFractionDigits = 1) {
  if (!Number.isFinite(value)) return '—';
  const formatter = maximumFractionDigits === 1 ? numberFormat : new Intl.NumberFormat('en', { maximumFractionDigits });
  return formatter.format(value);
}

export function dateTime(value) {
  if (value == null) return '—';
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return '—';
  const pad = (part) => String(part).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function duration(start, end = null, now = Date.now()) {
  if (!start) return '—';
  const delta = (end ? new Date(end).getTime() : now) - new Date(start).getTime();
  return Number.isFinite(delta) ? elapsed(delta) : '—';
}

function elapsed(milliseconds) {
  const seconds = Math.max(0, Math.floor(milliseconds / 1000));
  if (seconds < 60) return `${seconds} s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ${Math.floor(seconds / 60) % 60} min`;
  return `${Math.floor(seconds / 86400)} d ${Math.floor(seconds / 3600) % 24} h`;
}

export function ago(value, now = Date.now()) {
  if (!value) return '—';
  const delta = now - new Date(value).getTime();
  if (!Number.isFinite(delta)) return '—';
  return delta < 1000 ? 'Now' : `${elapsed(delta)} ago`;
}

export function ansiStripper() {
  let state = 'text';
  let carriageReturn = false;
  return (chunk) => {
    let result = '';
    for (const char of chunk) {
      if (state === 'control') {
        if (char === '\x07' || char === '\x9c') state = 'text';
        else if (char === '\x1b') state = 'terminator';
      } else if (state === 'terminator') {
        state = char === '\\' ? 'text' : 'control';
      } else if (state === 'escape') {
        if (char === '[') state = 'sequence';
        else if (']P^_X'.includes(char)) state = 'control';
        else state = char >= ' ' && char <= '/' ? 'intermediate' : 'text';
      } else if (state === 'sequence' || state === 'intermediate') {
        if (char === '\x1b') state = 'escape';
        else if (char >= (state === 'sequence' ? '@' : '0') && char <= '~') state = 'text';
      } else if (char === '\x1b') {
        state = 'escape';
      } else if (char === '\x9b') {
        state = 'sequence';
      } else if ('\x90\x98\x9d\x9e\x9f'.includes(char)) {
        state = 'control';
      } else {
        if (char === '\r') result += '\n';
        else if (char === '\n' ? !carriageReturn : char === '\t' || char >= ' ' && !(char >= '\x7f' && char <= '\x9f')) result += char;
        carriageReturn = char === '\r';
      }
    }
    return result;
  };
}

export function preflightBlock(preflight) {
  if (!preflight) return 'Checking the host…';
  const failed = preflight.checks.filter(({ status }) => status !== 'ok');
  if (failed.length) {
    return `${failed.length === 1 ? '1 pre-flight check needs' : `${failed.length} pre-flight checks need`} attention: ${failed[0].label}.`;
  }
  return null;
}

// Simulator IDs stay unchanged for bag queries and playback.
export function lapLabel(lap, warmupLap = 1) {
  if (!Number.isInteger(lap) || lap < 1) return 'Outside laps';
  if (lap === warmupLap) return 'Warm-up';
  return `Lap ${lap - Number(Number.isInteger(warmupLap) && lap > warmupLap)}`;
}
