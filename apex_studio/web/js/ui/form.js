import { h } from '../core/dom.js';

export function field({ label, input, hint }) {
  return h('label', { class: 'field' }, h('span', { class: 'field-label' }, label), input,
    hint ? h('span', { class: 'secondary' }, hint) : null);
}

export function select({ options, value, ...props }) {
  return h('select', { class: 'input', ...props }, options.map((option) => h('option', {
    value: option.value, selected: option.value === value, disabled: option.disabled,
  }, option.label)));
}

let group = 0;

export function segmented({ label, name = `segment-${++group}`, options, value, onChange }) {
  return h('fieldset', { class: 'segments' }, h('legend', { class: 'sr-only' }, label),
    options.map((option) => h('label', null, h('input', {
      type: 'radio', name, value: option.value, checked: option.value === value, disabled: option.disabled,
      onchange: (event) => onChange(event.currentTarget.value),
    }), h('span', null, option.label))));
}

function toggle({ label, checked, onChange, ...props }) {
  return h('label', { class: 'switch' },
    h('input', { ...props, type: 'checkbox', role: 'switch', checked,
      onchange: (event) => onChange?.(event.currentTarget.checked) }), h('span', null, label));
}
export { toggle as switch };

export function number(props = {}) {
  return h('input', { class: 'input', ...props, type: 'number' });
}

export function textInput(props = {}) {
  return h('input', { class: 'input', type: 'text', ...props });
}
