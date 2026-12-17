import { h } from '../core/dom.js';
import { ansiStripper } from '../core/format.js';
import { toast } from '../core/toast.js';
import { button } from './primitives.js';

const MAX_TEXT = 256 * 1024;

export function logview({ fetch, label = 'Job log', tools = false }) {
  let offset = 0, following = true, destroyed = false, timer, text = '';
  let stripAnsi = ansiStripper(), needle = '', nextMatch = 0, version = 0;
  const message = h('span', { class: 'log-status', role: 'status' }, 'Loading log…');
  const output = h('pre', { class: 'log-output', tabindex: 0, 'aria-label': label, onscroll: () => {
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
  const search = tools ? h('input', { type: 'search', placeholder: 'Find in visible log', 'aria-label': 'Find in visible log',
    oninput: (event) => {
      needle = event.target.value;
      nextMatch = 0;
      find();
    },
    onkeydown: (event) => { if (event.key === 'Enter') { event.preventDefault(); find(); } },
  }) : null;
  const wrap = tools ? button({ label: 'Wrap', size: 'small', variant: 'ghost', onclick: () => {
    const wrapped = output.classList.toggle('log-wrap');
    wrap.setAttribute('aria-pressed', String(wrapped));
  } }) : null;
  wrap?.setAttribute('aria-pressed', 'false');
  const end = tools ? button({ label: 'Jump to end', size: 'small', variant: 'ghost', onclick: () => {
    clearTimeout(timer);
    version++;
    text = '';
    stripAnsi = ansiStripper();
    output.textContent = '';
    offset = -1;
    updateFollow(true);
    poll();
  } }) : null;
  const element = h('section', { class: 'logview', 'aria-label': 'Log output' },
    h('div', { class: 'log-toolbar' }, h('h3', null, 'Log'), message, search, wrap, end, follow, copy), output,
    h('p', { class: 'log-foot secondary', hidden: true }, 'Showing the latest log output.'));
  const footprint = element.lastElementChild;
  updateFollow(true);

  function updateFollow(value) {
    following = value;
    follow.setAttribute('aria-pressed', String(value));
  }

  function find() {
    output.textContent = text;
    if (!needle) return;
    const body = text.toLowerCase(), query = needle.toLowerCase();
    let index = body.indexOf(query, nextMatch);
    if (index < 0) index = body.indexOf(query);
    if (index < 0) {
      message.textContent = 'No match';
      return;
    }
    const match = h('mark', null, text.slice(index, index + needle.length));
    output.replaceChildren(text.slice(0, index), match, text.slice(index + needle.length));
    nextMatch = index + needle.length;
    updateFollow(false);
    match.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  async function poll() {
    const current = version;
    let delay = 700;
    try {
      const data = await fetch(offset);
      if (destroyed || current !== version) return;
      if (data.next_offset > offset) delay = data.finished ? 700 : data.next_offset - offset >= 65536 ? 0 : 700;
      offset = data.next_offset;
      if (data.text) {
        const combined = text + stripAnsi(data.text);
        footprint.hidden = footprint.hidden && combined.length <= MAX_TEXT;
        text = combined.slice(-MAX_TEXT);
        if (needle) { nextMatch = Math.max(0, nextMatch - needle.length); find(); }
        else output.textContent = text;
        copy.disabled = !text;
        if (following) output.scrollTop = output.scrollHeight;
      }
      message.textContent = data.finished ? (text ? 'Complete' : 'No output') : 'Live';
      if (data.finished) return;
    } catch (error) {
      if (destroyed || current !== version || error.name === 'AbortError') return;
      message.textContent = error.message;
    }
    if (!destroyed) timer = setTimeout(poll, delay);
  }
  element.ready = poll();
  element.destroy = () => { destroyed = true; clearTimeout(timer); };
  return element;
}
