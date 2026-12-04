#!/usr/bin/env python3
"""Observe a raceline workspace or run a configured offline optimizer from localhost."""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import urlopen
import webbrowser

REPO = Path(__file__).resolve().parents[2]
if __package__ in ('', None):
    sys.path.insert(0, str(REPO))

from apex_studio.optimizer_view import (
    Dashboard as OptimizerView, INPUT_DIRECTIONS, ROUTE_ID, SESSION_ACTIONS,
    public_inputs, public_route_preview, session_backend, validation_supervisor,
)
from raceline_optimizer.optimizer_input_catalog import MAX_INPUT_SEED as SEED_LIMIT
from raceline_optimizer.ros_map_io import MAX_PGM as PGM_LIMIT, MAX_YAML as YAML_LIMIT

HTML = Path(__file__).with_suffix('.html')
SESSION_API = '/api/optimizer-session'
INPUT_API = '/api/optimizer-inputs'
# Fixed-width, uncompressed upload envelope. No filenames or user-controlled paths.
INPUT_HEADER = struct.Struct('!4sIII')
PRACTICE_MAP = REPO/'f1tenth_planning/maps/practice.pgm'


def json_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':')).encode()


def read_limited_file(path, limit):
    with path.open('rb') as stream:
        data = stream.read(limit+1)
    if not 0 < len(data) <= limit:
        raise ValueError('Invalid bundled map')
    return data


def read_input_bundle(stream, length, *, allow_seed=True):
    def exact(n):
        part = stream.read(n)
        if len(part) != n:
            raise ValueError('Incomplete upload')
        return part
    magic, pgm, yaml_size, seed = INPUT_HEADER.unpack(exact(INPUT_HEADER.size))
    if (magic != b'RCI1' or pgm > PGM_LIMIT or yaml_size > YAML_LIMIT or seed > SEED_LIMIT
            or (seed and not allow_seed) or bool(pgm) != bool(yaml_size) or length != INPUT_HEADER.size+pgm+yaml_size+seed):
        raise ValueError('Invalid bundle')
    if pgm:
        image, metadata = exact(pgm), exact(yaml_size)
    else:
        image = read_limited_file(PRACTICE_MAP, PGM_LIMIT)
        metadata = read_limited_file(PRACTICE_MAP.with_suffix('.yaml'), YAML_LIMIT)
    return image, metadata, (exact(seed) if seed else None)


class Dashboard(OptimizerView):
    def __init__(self, root, session=None, *, inputs=None):
        if session is not None and inputs is not None:
            raise ValueError('Select either a pinned session or input setup')
        super().__init__(root, session)
        self.inputs = inputs
        self.input_mutation = threading.Lock()

    def snapshot(self):
        if self.inputs is not None:
            return dict(mode='inputs', name='Offline optimizer')
        return super().snapshot()

    def retry(self, ident):
        """Queue only an existing failed certificate; never execute shell input."""
        from tools.raceline.optimizer_mpc_validation import certified_exports, request_retry
        with self.lock:
            state = self.optional('mpc_validation/state.json', {})
            if not validation_supervisor(self.workspace.root, state):
                raise RuntimeError('Automatic test supervisor is not running')
            if not isinstance(ident, str) or not re.fullmatch(r'[a-f0-9]{16}', ident):
                raise ValueError('Choose a recorded candidate to retry')
            attempt = next((a for a in reversed(state.get('attempts', [])) if a.get('id') == ident), None)
            if not attempt or attempt.get('status') in ('running', 'completed'):
                raise ValueError('Only a failed recorded test can be retried')
            if ident in state.get('pending', []):
                return dict(status='already_queued')
            if not any(item['id'] == ident for item in certified_exports(self.workspace.root)):
                raise ValueError('Source certificate no longer verifies')
            for path in (self.workspace.root/'mpc_validation/retry_requests').glob('*.json'):
                if self.optional(path).get('witness_prefix') == ident:
                    return dict(status='already_queued')
            request_retry(self.workspace.root, ident)
            self.last_poll = 0.
            return dict(status='queued')


def handler_for(dashboard):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def json_reply(self, result, status):
            body = json_bytes(result)
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def only_loopback(self):
            return self.server.server_address[0] == self.client_address[0] == '127.0.0.1'

        def session_action(self):
            if not self.only_loopback():
                return self.json_reply(dict(error='Loopback control only.'),403)
            if dashboard.session is None:
                return self.json_reply(dict(error='Optimizer control is not configured.'),405)
            fetch_site = self.headers.get('Sec-Fetch-Site')
            if fetch_site is not None and fetch_site != 'same-origin':
                return self.json_reply(dict(error='Same-origin control only.'),403)
            try:
                length_headers = self.headers.get_all('Content-Length') or []
                if (self.headers.get_all('Content-Type') != ['application/json']
                        or self.headers.get('Transfer-Encoding') is not None
                        or len(length_headers) != 1
                        or not re.fullmatch(r'[0-9]{1,3}', length_headers[0])):
                    raise ValueError
                length = int(length_headers[0])
                if not 0 < length <= 128:
                    raise ValueError
                self.connection.settimeout(3.)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError
                def unique(pairs):
                    data = dict(pairs)
                    if len(pairs) != len(data):
                        raise ValueError
                    return data
                payload = json.loads(body, object_pairs_hook=unique)
                if (not isinstance(payload, dict) or set(payload) != {'action'}
                        or payload['action'] not in SESSION_ACTIONS):
                    raise ValueError
            except (ValueError, TypeError, OSError):
                return self.json_reply(dict(error='Expected one allowed optimizer action.'),400)
            try:
                result = dashboard.session.action(payload['action'])
                self.json_reply(dashboard.optimizer_session(result),200)
            except Exception as error:
                if isinstance(error, session_backend().SessionConflict):
                    return self.json_reply(dict(error='That action is not available in the current state.'),409)
                self.json_reply(dict(error='Optimizer control is temporarily unavailable. Check the local dashboard log.'),503)

        def input_request(self, operation):
            if not self.only_loopback():
                return self.json_reply(dict(error='Loopback control only.'),403)
            if dashboard.inputs is None:
                return self.json_reply(dict(error='Input setup was not enabled.'),405)
            if self.headers.get_all('Sec-Fetch-Site') not in (None, ['same-origin']):
                return self.json_reply(dict(error='Same-origin control only.'),403)
            preview = operation == 'preview'
            prepare = operation == 'prepare'
            upload = preview or prepare
            revision = None
            if not preview:
                token = self.headers.get('If-Match', '')
                if self.headers.get_all('If-Match') != [token] or not re.fullmatch(r'"(empty|[a-f0-9]{32})"',token):
                    return self.json_reply(dict(error='Refresh the selected run before making changes.'),428)
                revision = None if token == '"empty"' else token[1:-1]
            route, direction = None, None
            if prepare:
                route = self.headers.get('X-Optimizer-Route', '')
                direction = self.headers.get('X-Optimizer-Direction', '')
                if (self.headers.get_all('X-Optimizer-Route') != [route] or not ROUTE_ID.fullmatch(route)
                        or self.headers.get_all('X-Optimizer-Direction') != [direction] or direction not in INPUT_DIRECTIONS):
                    return self.json_reply(dict(error='Select a previewed closed route and its racing direction first.'),400)
            if not dashboard.input_mutation.acquire(blocking=False):
                return self.json_reply(dict(error='Another change is in progress.'),409)
            try:
                content_type = 'application/octet-stream' if upload else 'application/json'
                limit = INPUT_HEADER.size+PGM_LIMIT+YAML_LIMIT+(SEED_LIMIT if prepare else 0) if upload else 128
                headers = self.headers.get_all('Content-Length') or []
                if (self.headers.get_all('Content-Type') != [content_type]
                        or self.headers.get('Transfer-Encoding') is not None or len(headers) != 1
                        or not re.fullmatch('[0-9]{1,9}',headers[0])):
                    return self.json_reply(dict(error='Malformed request.'),400)
                length = int(headers[0])
                if length > limit:
                    return self.json_reply(dict(error='Input exceeds its size limit.'),413)
                if length < (INPUT_HEADER.size if upload else 1):
                    return self.json_reply(dict(error='Incomplete request.'),400)
                self.connection.settimeout(10.)
                if upload:
                    data = read_input_bundle(self.rfile, length, allow_seed=prepare)
                    if preview:
                        preview_map = getattr(dashboard.inputs, 'preview_for_create', dashboard.inputs.preview)
                        result = preview_map(*data[:2])
                        return self.json_reply(public_route_preview(result),200)
                    result = dashboard.inputs.create(*data, expected_revision=revision,
                                                     route_id=route,direction=direction)
                else:
                    # No arbitrary fields, path, command or solver arguments.
                    raw = self.rfile.read(length)
                    item = json.loads(raw, object_pairs_hook=list)
                    if len(raw) != length or item not in ([('action', name)] for name in SESSION_ACTIONS):
                        return self.json_reply(dict(error='Expected a single permitted action.'),400)
                    result = dashboard.inputs.action(item[0][1], expected_revision=revision)
                self.json_reply(public_inputs(result),201 if prepare else 200)
            except RuntimeError:
                self.json_reply(dict(error='The run changed or this action is no longer available. Refresh its status.'),409)
            except (TypeError, ValueError, struct.error):
                message = ('No usable preview. Check that the P5 PGM and metric ROS YAML describe a closed driveable circuit.'
                           if preview else 'Inputs did not match the previewed route, map settings or NPZ command-witness format.'
                           if prepare else 'Invalid optimizer action.')
                self.json_reply(dict(error=message),400)
            except Exception:
                self.json_reply(dict(error='Local optimizer service unavailable. No action was confirmed.'),503)
            finally:
                dashboard.input_mutation.release()

        def do_POST(self):
            # Same-origin JSON only: no cross-site form/DNS-rebinding control.
            host = self.headers.get('Host')
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if (host not in allowed or self.headers.get_all('Host') != [host]
                    or self.headers.get_all('Origin') != ['http://'+host]):
                self.send_error(403, 'Same-origin requests only')
                return
            if self.path in (INPUT_API+'/preview',INPUT_API+'/prepare',INPUT_API+'/action'):
                return self.input_request(self.path.removeprefix(INPUT_API+'/'))
            if self.path == SESSION_API+'/action':
                self.session_action()
                return
            if self.path != '/api/retry':
                self.send_error(404)
                return
            if dashboard.inputs is not None or dashboard.session is not None or dashboard.is_autonomous():
                self.send_error(405, 'Unity retry is not available for offline optimizer sessions')
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if self.headers.get('Content-Type') != 'application/json' or not 0 < length <= 256:
                    raise ValueError('Expected a small JSON request')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('Expected a JSON object')
                result, status = dashboard.retry(payload.get('id')), 202
            except (ValueError, TypeError) as error:
                result, status = dict(error=str(error)), 400
            except (OSError, RuntimeError) as error:
                result, status = dict(error=str(error)), 503
            body = json_bytes(result)
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            # Localhost-only, no CORS or generic file serving.
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            host = self.headers.get('Host')
            if host not in allowed or self.headers.get_all('Host') != [host]:
                self.send_error(403, 'Localhost only')
                return
            if self.headers.get_all('Origin') not in (None, [f'http://{host}']):
                self.send_error(403, 'Same-origin requests only')
                return
            path = urlsplit(self.path).path
            if path == INPUT_API:
                if self.path != path:
                    return self.send_error(404)
                if not self.only_loopback():
                    return self.json_reply(dict(error='Loopback control only.'),403)
                try:
                    state = public_inputs(dashboard.inputs.status()) if dashboard.inputs is not None else dict(configured=False)
                    return self.json_reply(state,200)
                except Exception:
                    return self.json_reply(dict(error='Input campaign status is temporarily unavailable.'),503)
            if dashboard.inputs is not None and self.path not in ('/', '/api/snapshot', '/api/health', SESSION_API):
                return self.send_error(404)
            if path == SESSION_API:
                if self.path != path:
                    self.send_error(404)
                    return
                if not self.only_loopback():
                    return self.json_reply(dict(error='Loopback control only.'),403)
                try:
                    return self.json_reply(dashboard.optimizer_session(),200)
                except Exception:
                    return self.json_reply(dict(error='Optimizer status is temporarily unavailable.'),503)
            disposition = None
            try:
                if path == '/':
                    body, mime = HTML.read_bytes(), 'text/html; charset=utf-8'
                elif path == '/api/snapshot':
                    body, mime = json_bytes(dashboard.snapshot()), 'application/json'
                elif path == '/api/track':
                    body, mime = json_bytes(dashboard.track()), 'application/json'
                elif path == '/api/health':
                    body, mime = json_bytes(dict(mode='inputs') if dashboard.inputs is not None
                                            else dict(workspace=str(dashboard.workspace.root))), 'application/json'
                elif path == '/map.png':
                    with dashboard.lock:
                        body, _ = dashboard.map_payload()
                    mime = 'image/png'
                elif path.startswith('/download/'):
                    with dashboard.lock:
                        selected = dashboard.download(path.removeprefix('/download/'))
                        body = selected.read_bytes()
                    mime = 'application/json' if selected.suffix == '.json' else 'text/csv'
                    disposition = f'attachment; filename="{selected.name}"'
                else:
                    self.send_error(404)
                    return
            except (OSError, KeyError, ValueError, TypeError, RuntimeError) as error:
                message = ('The optimizer track evidence is temporarily unavailable.'
                           if dashboard.session is not None else str(error))
                body, mime = json_bytes(dict(error=message)), 'application/json'
                self.send_response(503)
            else:
                self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                             "style-src 'self' 'unsafe-inline'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            if disposition:
                self.send_header('Content-Disposition', disposition)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return Handler


def select_workspace(value):
    if value:
        root = Path(value).resolve()
    else:
        runs = REPO/'live_runs'
        choices = sorted({path.parent for path in runs.glob('optimizer_*/optimizer.json')} |
                         {path.parent for path in runs.glob('*/search.json')})
        if len(choices) != 1:
            raise ValueError('Specify a workspace directory. Found: '+', '.join(str(v) for v in choices))
        root = choices[0]
    if not any((root/name).is_file() for name in ('optimizer.json', 'search.json')):
        raise ValueError(f'No optimizer.json or search.json in {root}')
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', nargs='?', help='optimizer output; auto-select only if exactly one exists')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--serve', action='store_true', help='serve the local dashboard in this terminal')
    control = parser.add_mutually_exclusive_group()
    control.add_argument('--inputs-dir', type=Path,
                         help='open local map/optional seed setup in a private run directory (requires --serve)')
    control.add_argument('--optimizer-session-config', type=Path,
                        help='enable offline optimizer controls from a trusted local config (requires --serve)')
    parser.add_argument('--no-open', action='store_true', help='print URL without opening a browser')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('port must be between 1024 and 65535')
    session = inputs = None
    if args.inputs_dir is not None and (not args.serve or args.workspace is not None):
        parser.error('--inputs-dir requires --serve and cannot be combined with a workspace')
    if args.optimizer_session_config is not None and not args.serve:
        parser.error('--optimizer-session-config requires --serve')
    try:
        if args.inputs_dir is not None:
            import sys
            if str(REPO) not in sys.path:
                sys.path.insert(0,str(REPO))
            from raceline_optimizer.optimizer_input_catalog import InputCampaignCatalog
            root = args.inputs_dir.absolute()
            inputs = InputCampaignCatalog(root)
        elif args.optimizer_session_config is not None:
            session = session_backend().OptimizerSession(args.optimizer_session_config)
            root = session.workspace
            if args.workspace is not None and Path(args.workspace).resolve() != root:
                raise ValueError('Workspace does not match the configured optimizer session')
        else:
            root = select_workspace(args.workspace)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    url = f'http://127.0.0.1:{args.port}/'
    if args.serve:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(Dashboard(root, session, inputs=inputs)))
        server.daemon_threads = True
        kind = 'Map and seed' if inputs is not None else 'Optimizer control' if session else 'Read-only optimizer'
        print(f'{kind} dashboard: {url}\nWorkspace: {root}', flush=True)
        try:
            server.serve_forever(poll_interval=.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return
    try:
        with urlopen(url+'api/health', timeout=1) as response:
            existing = json.load(response)
    except OSError:
        existing = None
    if existing is not None and existing.get('workspace') != str(root):
        parser.error(f'Port {args.port} serves another workspace; select --port with an unused port')
    unit = 'sdu-optimizer-dashboard-'+hashlib.sha256(f'{root}:{args.port}'.encode()).hexdigest()[:12]
    if existing is None:
        import sys
        subprocess.run(['systemctl', '--user', 'reset-failed', unit+'.service'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run(['systemd-run', '--user', f'--unit={unit}', '--property=Nice=10',
                        '--setenv=OPENBLAS_NUM_THREADS=1', '--setenv=OMP_NUM_THREADS=1',
                        sys.executable, '-u', str(Path(__file__).resolve()), str(root),
                        '--serve', '--port', str(args.port)], check=True)
        for _ in range(30):
            try:
                with urlopen(url+'api/health', timeout=.5) as response:
                    if json.load(response).get('workspace') != str(root):
                        raise RuntimeError('Another dashboard has claimed the port')
                break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError(f'Dashboard did not start; inspect journalctl --user -u {unit}')
    print(f'Dashboard: {url}\nRead-only. Closing the browser does not stop IPOPT.\n'
          f'Stop this viewer only: systemctl --user stop {unit}.service')
    if not args.no_open:
        webbrowser.open(url)


if __name__ == '__main__':
    main()
