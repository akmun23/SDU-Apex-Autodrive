import { h } from '../core/dom.js';
import { icon as glyph } from '../core/icons.js';

export function button({ label, icon, variant = 'secondary', size = '', onclick, disabled, loading }) {
  return h('button', {
    class: `button button-${variant} ${size ? `button-${size}` : ''}`.trim(),
    type: 'button', onclick, disabled: Boolean(disabled || loading), 'aria-busy': loading ? 'true' : null,
    'aria-label': size === 'icon' ? label : null, title: size === 'icon' ? label : null,
  }, typeof icon === 'string' ? glyph(icon, 16) : icon, size === 'icon' ? null : h('span', null, label));
}
