import { route, startRouter } from './core/router.js';
import { shell } from './shell.js';

route('/', () => import('./pages/home.js'));
route('/sim', () => import('./pages/sim/page.js'));
route('/mapping', () => import('./pages/mapping/page.js'));
route('/optimizer', () => import('./pages/optimizer/page.js'));
route('/runs', () => import('./pages/runs/list.js'));
route('/runs/compare', () => import('./pages/runs/compare.js'));
route('/runs/:id/:tab?', () => import('./pages/runs/detail.js'));
route('/maps', () => import('./pages/maps/list.js'));
route('/maps/:id', () => import('./pages/maps/detail.js'));
route('/params', () => import('./pages/params/page.js'));
route('/repo', () => import('./pages/repo/list.js'));
route('/repo/file', () => import('./pages/repo/file.js'));
route('/repo/:id/:tab?', () => import('./pages/repo/component.js'));
route('/docs', () => import('./pages/docs/page.js'));
route('/search', () => import('./pages/search/page.js'));
route('/tests', () => import('./pages/tests/page.js'));
route('/jobs/:id?', () => import('./pages/jobs.js'));

const app = shell();
document.body.append(app.el);
startRouter(app.outlet, app.setTitle);
