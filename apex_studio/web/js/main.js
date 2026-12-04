import { route, startRouter } from './core/router.js';
import { shell } from './shell.js';

route('/', () => import('./pages/home.js'));
route('/jobs/:id?', () => import('./pages/jobs.js'));

const app = shell();
document.body.append(app.el);
startRouter(app.outlet, app.setTitle);
