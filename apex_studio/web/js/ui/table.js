import { h } from '../core/dom.js';

export function table({ columns, rows, onRowClick, sort, empty }) {
  const section = h('div', { class: 'table-wrap' });
  if (!rows.length) {
    section.append(empty ?? h('p', { class: 'table-empty' }, 'No rows'));
    return section;
  }
  let order = sort || {};
  function render(focusKey) {
    const column = columns.find(({ key }) => key === order.key);
    const sorted = [...rows];
    if (column) {
      sorted.sort((a, b) => {
        const first = a[column.key], second = b[column.key];
        const comparison = column.compare ? column.compare(a, b)
          : typeof first === 'number' && typeof second === 'number' ? first - second
            : String(first ?? '').localeCompare(String(second ?? ''), undefined, { numeric: true });
        return order.direction === 'desc' ? -comparison : comparison;
      });
    }
    const header = h('tr', null, columns.map(({ key, label, numeric, sortable }) => {
      const current = key === order.key;
      const direction = order.direction === 'desc' ? 'descending' : 'ascending';
      return h('th', {
        scope: 'col', class: numeric ? 'numeric' : null, 'aria-sort': current ? direction : null,
      }, sort !== false && sortable !== false ? h('button', {
        type: 'button', dataset: { column: key },
        onclick: () => {
          order = { key, direction: current && direction === 'ascending' ? 'desc' : 'asc' };
          render(key);
        },
      }, label, current ? h('span', { 'aria-hidden': 'true' }, direction === 'ascending' ? ' ↑' : ' ↓') : null) : label);
    }));
    const body = sorted.map((row) => h('tr', onRowClick ? {
      class: 'clickable-row', tabindex: 0,
      onclick: (event) => {
        if (!event.target.closest('a,button,input,select')) onRowClick(row);
      },
      onkeydown: (event) => {
        if (event.target !== event.currentTarget || !['Enter', ' '].includes(event.key)) return;
        event.preventDefault();
        onRowClick(row);
      },
    } : null, columns.map(({ key, numeric, render: cell }) =>
      h('td', { class: numeric ? 'numeric' : null }, cell ? cell(row[key], row) : row[key]))));
    section.replaceChildren(h('table', null, h('thead', null, header), h('tbody', null, body)));
    if (focusKey) Array.from(section.querySelectorAll('th button')).find((node) => node.dataset.column === focusKey)?.focus();
  }
  render();
  return section;
}
