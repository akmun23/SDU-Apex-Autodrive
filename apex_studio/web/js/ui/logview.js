import { h } from '../core/dom.js';
import { ansiStripper } from '../core/format.js';
import { toast } from '../core/toast.js';
import { button } from './button.js';

const MAX_TEXT = 256 * 1024;

export function logview({ fetch }) {
  let offset = 0, following = true, destroyed = false, timer, text = '';
  const stripAnsi = ansiStripper();
  const message = h('span', { class: 'log-status', role: 'status' }, 'Loading log…');
  const output = h('pre', { class: 'log-output', tabindex: 0, 'aria-label': 'Job log', onscroll: () => {
    updateFollow(output.scrollHeight - output.clientHeight - output.scrollTop <= 6);
  } });
  const follow = button({ label: 'Follow', size: 'small', variant: 'ghost', onclick: () => {
    updateFollow(!following);
    if (following) output.scrollTop = output.scrollHeight;
  } });
  const copy = button({ label: 'Copy log', icon: 'copy', size: 'small', variant: 'ghost', disabled: true, onclick: async () => {
    try {
      await navigator.clipboard.writeText(text);
      toast('Log copied.');
    } catch {
      toast('Studio could not copy the log.', 'bad');
    }
  } });
  const element = h('section', { class: 'logview', 'aria-label': 'Log output' },
    h('div', { class: 'log-toolbar' }, h('h3', null, 'Log'), message, follow, copy), output,
    h('p', { class: 'log-foot secondary', hidden: true }, 'Showing the latest log output.'));
  const footprint = element.lastElementChild;
  updateFollow(true);

  function updateFollow(value) {
    following = value;
    follow.setAttribute('aria-pressed', String(value));
  }

  async function poll() {
    let delay = 700;
    try {
      const data = await fetch(offset);
      if (destroyed) return;
      if (data.next_offset > offset) delay = data.finished ? 700 : data.next_offset - offset >= 65536 ? 0 : 700;
      offset = data.next_offset;
      if (data.text) {
        const combined = text + stripAnsi(data.text);
        footprint.hidden = footprint.hidden && combined.length <= MAX_TEXT;
        text = combined.slice(-MAX_TEXT);
        output.textContent = text;
        copy.disabled = !text;
        if (following) output.scrollTop = output.scrollHeight;
      }
      message.textContent = data.finished ? (text ? 'Complete' : 'No output') : 'Live';
      if (data.finished) return;
    } catch (error) {
      if (destroyed || error.name === 'AbortError') return;
      message.textContent = error.message;
    }
    if (!destroyed) timer = setTimeout(poll, delay);
  }
  element.ready = poll();
  element.destroy = () => { destroyed = true; clearTimeout(timer); };
  return element;
}
