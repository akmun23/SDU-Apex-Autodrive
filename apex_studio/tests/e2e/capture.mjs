#!/usr/bin/env node
// Headless-Chrome visual smoke check for Apex Studio: loads routes, reports console and network
// problems, optionally runs scripted steps, and writes one PNG per route.
//
//   node capture.mjs --url http://127.0.0.1:8700 --out DIR [--width 1440] [--height 900] [--theme dark|light]
//        [--wait-for CSS] [--settle MS] [--eval JS] [--full] route [route ...]
//   --full captures the whole scrollable page instead of the first viewport.
//
// A route is a hash route such as `#/runs`. `route@selector` first clicks `selector`
// (for example `#/runs@[data-tab="solver"]`). The process exits 1 if any page logs an error.
import { spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const args = process.argv.slice(2);
const opt = { url: 'http://127.0.0.1:8700', out: '.', width: 1440, height: 900, theme: 'dark', waitFor: '', settle: 700, eval: '', full: false };
const routes = [];
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--url') opt.url = args[++i];
  else if (a === '--out') opt.out = args[++i];
  else if (a === '--width') opt.width = +args[++i];
  else if (a === '--height') opt.height = +args[++i];
  else if (a === '--theme') opt.theme = args[++i];
  else if (a === '--wait-for') opt.waitFor = args[++i];
  else if (a === '--settle') opt.settle = +args[++i];
  else if (a === '--eval') opt.eval = args[++i];
  else if (a === '--full') opt.full = true;
  else routes.push(a);
}
if (!routes.length) routes.push('#/');
mkdirSync(opt.out, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const profile = mkdtempSync(join(tmpdir(), 'apex-chrome-'));
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(process.env.CHROME || 'google-chrome', [
  '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-sandbox',
  '--disable-gpu', '--hide-scrollbars', '--no-first-run', '--disable-extensions', '--force-color-profile=srgb',
  `--force-prefers-color-scheme=${opt.theme}`, 'about:blank',
], { stdio: 'ignore' });

async function target() {
  for (let i = 0; i < 60; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find((t) => t.type === 'page');
      if (page) return page.webSocketDebuggerUrl;
    } catch { /* chrome still starting */ }
    await sleep(250);
  }
  throw new Error('Chrome did not start');
}

const ws = new WebSocket(await target());
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
let nextId = 1;
const pending = new Map();
const problems = [];
const events = [];
ws.onmessage = (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) {
    const { res, rej } = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
  } else if (msg.method) events.push(msg);
};
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = nextId++;
  pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params }));
});

await send('Page.enable'); await send('Runtime.enable'); await send('Log.enable'); await send('Network.enable');
await send('Emulation.setDeviceMetricsOverride', { width: opt.width, height: opt.height, deviceScaleFactor: 1, mobile: false });
await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: opt.theme }] });

const evaluate = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
const waitFor = async (selector, ms = 15000) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await evaluate(`!!document.querySelector(${JSON.stringify(selector)})`)) return true;
    await sleep(100);
  }
  return false;
};

const report = [];
let first = true;
for (const entry of routes) {
  const [route, click] = entry.split('@');
  events.length = 0;
  const target = opt.url.replace(/\/$/, '') + '/' + route;
  if (first) { await send('Page.navigate', { url: target }); first = false; }
  else { await evaluate(`location.hash = ${JSON.stringify(route.replace(/^[^#]*/, ''))}`); }
  await sleep(300);
  await waitFor('body[data-ready="1"]', 20000);
  if (opt.waitFor) await waitFor(opt.waitFor, 20000);
  if (opt.theme) await evaluate(`document.documentElement.dataset.theme = ${JSON.stringify(opt.theme)}`);
  if (click) { if (!(await waitFor(click, 5000))) problems.push(`${route}: click target missing ${click}`); else await evaluate(`document.querySelector(${JSON.stringify(click)}).click()`); }
  if (opt.eval) await evaluate(opt.eval);
  await sleep(opt.settle);
  if (opt.full) {
    const h = await evaluate('Math.min(8000, Math.max(document.documentElement.scrollHeight, document.body.scrollHeight))');
    await send('Emulation.setDeviceMetricsOverride', { width: opt.width, height: Math.max(h, opt.height), deviceScaleFactor: 1, mobile: false });
    await sleep(300);
  }
  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  if (opt.full) await send('Emulation.setDeviceMetricsOverride', { width: opt.width, height: opt.height, deviceScaleFactor: 1, mobile: false });
  const name = (route.replace(/[^A-Za-z0-9]+/g, '_').replace(/^_|_$/g, '') || 'home') + (click ? '_' + click.replace(/[^A-Za-z0-9]+/g, '_').replace(/^_|_$/g, '') : '');
  writeFileSync(join(opt.out, `${name}.png`), Buffer.from(shot.data, 'base64'));
  const local = [];
  for (const e of events) {
    if (e.method === 'Runtime.exceptionThrown') local.push('exception: ' + (e.params.exceptionDetails.exception?.description || e.params.exceptionDetails.text));
    else if (e.method === 'Runtime.consoleAPICalled' && ['error', 'assert'].includes(e.params.type)) local.push('console.' + e.params.type + ': ' + e.params.args.map((a) => a.value ?? a.description).join(' '));
    else if (e.method === 'Log.entryAdded' && e.params.entry.level === 'error') local.push('log: ' + e.params.entry.text + ' ' + (e.params.entry.url || ''));
    else if (e.method === 'Network.loadingFailed' && !e.params.canceled) local.push('network failed: ' + e.params.errorText);
    else if (e.method === 'Network.responseReceived' && e.params.response.status >= 400) local.push(`http ${e.params.response.status}: ${e.params.response.url}`);
  }
  const metrics = await evaluate(`({scrollW: document.documentElement.scrollWidth, scrollH: document.documentElement.scrollHeight, title: document.title})`);
  report.push({ route: entry, png: `${name}.png`, problems: local, ...metrics });
  for (const p of local) problems.push(`${entry}: ${p}`);
}

writeFileSync(join(opt.out, 'report.json'), JSON.stringify({ routes: report, problems }, null, 2));
ws.close();
chrome.kill('SIGTERM');
await sleep(300);
rmSync(profile, { recursive: true, force: true });
for (const r of report) console.log(`${r.png}  ${r.scrollW}x${r.scrollH}  problems=${r.problems.length}`);
if (problems.length) { console.error(problems.join('\n')); process.exit(1); }
