import { modal } from './modal.js';

export function drawer(options) {
  const element = modal(options);
  element.classList.add('drawer');
  return element;
}
