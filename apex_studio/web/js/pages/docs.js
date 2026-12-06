import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { trackReady } from '../core/store.js';
import { empty } from '../ui/empty.js';
import { textInput } from '../ui/form.js';
import { renderMarkdown } from '../ui/markdown-view.js';
import { skeleton } from '../ui/skeleton.js';
import { activeAnchor, filterDocs, groupDocs, neighbours, outline, startDocument } from './docs-model.js';
import { fileHref } from './repo-model.js';

const docHref = (path, anchor) => `#/docs?path=${encodeURIComponent(path)}${anchor ? `&anchor=${encodeURIComponent(anchor)}` : ''}`;
const SPY_OFFSET = 110;

function indexList(docs, current) {
  if (!docs.length) return h('p', { class: 'secondary' }, 'No documents match.');
  return h('div', { class: 'docs-groups' }, groupDocs(docs).map(({ label, items }) => h('section', null, h('h3', { class: 'label' }, label),
    h('ul', null, items.map((doc) => h('li', null, h('a', { href: docHref(doc.path), 'aria-current': doc.path === current ? 'page' : null, title: doc.path }, doc.title)))))));
}

function pager(docs, path) {
  const { previous, next } = neighbours(docs, path);
  const link = (doc, direction) => (doc ? h('a', { class: `docs-pager-${direction}`, href: docHref(doc.path) },
    h('span', { class: 'label' }, direction === 'previous' ? 'Previous' : 'Next'), h('strong', null, doc.title)) : h('span'));
  return previous || next ? h('nav', { class: 'docs-pager', 'aria-label': 'Neighbouring documents' }, link(previous, 'previous'), link(next, 'next')) : null;
}

export default function documents({ query, signal, setTitle }) {
  setTitle('Documentation');
  let docs = [], filter = '';
  let removeSpy = () => {};
  const requested = query.get('path');
  const list = h('div', { class: 'docs-list' }, skeleton({ lines: 6 }));
  const article = h('article', { class: 'docs-article card' }, skeleton({ lines: 8 }));
  const toc = h('nav', { class: 'docs-toc', 'aria-label': 'On this page', hidden: true });
  const finder = textInput({ type: 'search', placeholder: 'Filter documents', 'aria-label': 'Filter documents', oninput: (event) => {
    filter = event.target.value;
    list.replaceChildren(indexList(filterDocs(docs, filter), requested ?? startDocument(docs)));
  } });

  function watch(headings, links) {
    let frame = 0;
    const update = () => {
      frame = 0;
      const active = activeAnchor(headings.map(({ anchor, element }) => ({ anchor, top: element.getBoundingClientRect().top })), SPY_OFFSET);
      for (const [anchor, link] of links) {
        if (anchor === active) {
          link.setAttribute('aria-current', 'location');
          link.scrollIntoView({ block: 'nearest' });
        } else link.removeAttribute('aria-current');
      }
    };
    const schedule = () => { frame ||= requestAnimationFrame(update); };
    addEventListener('scroll', schedule, { passive: true });
    update();
    return () => { removeEventListener('scroll', schedule); cancelAnimationFrame(frame); };
  }

  function show(doc, path) {
    const { el, outline: headings } = renderMarkdown(doc.text, { path: doc.path });
    setTitle(doc.title);
    article.replaceChildren(
      h('header', { class: 'docs-meta' }, h('a', { class: 'mono', href: fileHref(doc.path) }, doc.path), h('span', { class: 'secondary' }, `Modified ${doc.modified}`),
        h('a', { class: 'button button-small', href: fileHref(doc.path) }, icon('code', 15), 'Source')),
      h('div', { class: 'docs-body' }, el), pager(docs, path));
    const entries = outline(headings);
    const links = new Map();
    toc.hidden = entries.length < 2;
    toc.replaceChildren(h('h2', { class: 'label' }, 'On this page'), h('ul', null, entries.map(({ anchor, text, depth }) => {
      const link = h('a', { href: `#md-${anchor}`, style: { paddingInlineStart: `${depth * 12}px` }, onclick: (event) => {
        event.preventDefault();
        headings.find((item) => item.anchor === anchor)?.element.scrollIntoView({ block: 'start' });
        history.replaceState(null, '', docHref(path, anchor));
      } }, text);
      links.set(anchor, link);
      return h('li', null, link);
    })));
    removeSpy();
    removeSpy = entries.length > 1 ? watch(headings.filter(({ anchor }) => links.has(anchor)), links) : () => {};
    const target = query.get('anchor');
    if (target) requestAnimationFrame(() => headings.find((item) => item.anchor === target)?.element.scrollIntoView({ block: 'start' }));
  }

  async function load() {
    try {
      docs = (await api.get('/api/repo/docs', { signal })).docs;
      const path = requested ?? startDocument(docs);
      list.replaceChildren(indexList(docs, path));
      if (!path) {
        article.replaceChildren(empty({ icon: 'book', title: 'No documents', text: 'This checkout has no Markdown documents.' }));
        return;
      }
      try {
        show(await api.get(`/api/repo/doc?path=${encodeURIComponent(path)}`, { signal }), path);
      } catch (error) {
        if (!signal.aborted) article.replaceChildren(empty({ icon: 'warning', title: 'Document unavailable', text: error.message }));
      }
    } catch (error) {
      if (signal.aborted) return;
      list.replaceChildren();
      article.replaceChildren(empty({ icon: 'warning', title: 'Documentation unavailable', text: error.message }));
    }
  }
  trackReady(signal, load());

  return {
    el: h('div', { class: 'docs-page' },
      h('aside', { class: 'docs-index surface', 'aria-label': 'Documents' }, finder, list), article, toc),
    destroy: () => removeSpy(),
  };
}
