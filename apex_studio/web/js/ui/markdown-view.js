import { h } from '../core/dom.js';
import { tokenize } from '../core/highlight.js';
import { anchorsFor, imageSource, parse, resolveLink } from '../core/markdown.js';

const FENCE_LANGUAGES = { py: 'python', python: 'python', sh: 'shell', bash: 'shell', shell: 'shell', yaml: 'yaml', yml: 'yaml', json: 'json',
  cpp: 'cpp', 'c++': 'cpp', c: 'cpp', cuda: 'cpp', cmake: 'cmake', js: 'js', javascript: 'js', html: 'html', xml: 'xml', css: 'css', msg: 'msg' };

function codeBlock(block) {
  const language = FENCE_LANGUAGES[block.lang.toLowerCase()];
  const lines = tokenize(block.text, language ?? 'text');
  const source = h('pre', { class: 'md-code' }, h('code', null, lines.map((tokens, index) => [
    tokens.map(([kind, text]) => h('span', kind === 'plain' ? null : { class: `tok-${kind}` }, text)), index < lines.length - 1 ? '\n' : null])));
  return block.lang.toLowerCase() === 'mermaid'
    ? h('figure', { class: 'md-diagram' }, h('figcaption', { class: 'label' }, 'Diagram source (mermaid)'), source) : source;
}

// Renders markdown text to DOM. `path` is the repository-relative path of the document (for relative links and images).
// Headings get ids `md-<anchor>` so in-page links work under the hash router.
export function renderMarkdown(text, { path = '', anchors = null } = {}) {
  const tree = parse(text);
  const headings = tree.filter((block) => block.type === 'heading');
  const ids = anchors ?? anchorsFor(headings.map((block) => block.source));
  const outline = [];
  let heading = 0;
  const root = h('div', { class: 'markdown' });

  function inline(nodes) {
    return nodes.map((node) => {
      switch (node.type) {
        case 'text': return node.text;
        case 'code': return h('code', null, node.text);
        case 'strong': return h('strong', null, inline(node.children));
        case 'em': return h('em', null, inline(node.children));
        case 'image': {
          const source = imageSource(path, node.src);
          return source ? h('img', { class: 'md-image', src: source, alt: node.alt, loading: 'lazy' }) : h('span', { class: 'secondary' }, node.alt || 'image');
        }
        case 'link': {
          const target = resolveLink(path, node.href);
          if (!target) return h('span', null, inline(node.children));
          if (target.kind === 'external') return h('a', { href: target.href, target: '_blank', rel: 'noopener noreferrer' }, inline(node.children));
          if (target.kind === 'anchor') {
            return h('a', { href: `#md-${target.anchor}`, onclick: (event) => {
              event.preventDefault();
              root.querySelector(`[id="md-${CSS.escape(target.anchor)}"]`)?.scrollIntoView({ block: 'start' });
            } }, inline(node.children));
          }
          return h('a', { href: target.href }, inline(node.children));
        }
        default: return null;
      }
    });
  }

  function blocks(items) {
    return items.map((block) => {
      switch (block.type) {
        case 'heading': {
          const anchor = ids[heading] ?? '';
          heading += 1;
          const element = h(`h${Math.min(6, block.level)}`, { id: `md-${anchor}`, class: 'md-heading' }, inline(block.children));
          outline.push({ level: block.level, text: block.source, anchor, element });
          return element;
        }
        case 'paragraph': return h('p', null, inline(block.children));
        case 'code': return codeBlock(block);
        case 'quote': return h('blockquote', null, blocks(block.children));
        case 'rule': return h('hr');
        case 'list': return h(block.ordered ? 'ol' : 'ul', block.ordered && block.start !== 1 ? { start: block.start } : null,
          block.items.map((item) => h('li', null, item.length === 1 && item[0].type === 'paragraph' ? inline(item[0].children) : blocks(item))));
        case 'table': return h('div', { class: 'md-table table-wrap' }, h('table', null,
          h('thead', null, h('tr', null, block.header.map((cell, column) => h('th', { scope: 'col', style: block.align[column] ? { textAlign: block.align[column] } : null }, inline(cell))))),
          h('tbody', null, block.rows.map((row) => h('tr', null, row.map((cell, column) =>
            h('td', { style: block.align[column] ? { textAlign: block.align[column] } : null }, inline(cell))))))));
        default: return null;
      }
    });
  }

  root.append(...blocks(tree));
  return { el: root, outline };
}
