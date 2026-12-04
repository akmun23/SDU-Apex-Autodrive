"""Transport and page contracts for the standalone dashboard."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from apex_studio.tests.test_optimizer_view import DashboardFixture
from tools.raceline.optimizer_dashboard import Dashboard, handler_for


class DashboardHTTPTest(DashboardFixture):
    view_class = Dashboard

    def test_spatial_and_scout_evidence_served_at_real_dashboard_endpoint(self):
        state, _ = self.spatial_fixture(result='no_improvement', stage='done', outer={})
        report = 'round-000/191-drop/solve/report.json'
        self.write(report, dict(elapsed_s=5.5, ipopt_options=dict(max_cpu_time=8)))
        state['rounds'] = [dict(index=0, attempts=[dict(kind='scout', key='191-drop', solve_report=report)])]
        self.write('search.json', state)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        with urlopen(url+'/api/snapshot') as response:
            snapshot = json.load(response)
            self.assertEqual(snapshot['spatial']['outcome'], 'no_improvement')
            self.assertEqual(snapshot['attempts'][0]['solve']['wall_s'], 5.5)
            self.assertEqual(snapshot['attempts'][0]['solve']['cpu_cap_s'], 8)
        with urlopen(url+'/') as response:
            html = response.read().decode()
            self.assertIn('Fixed-time spatial search (V5)', html)
            self.assertIn('IPOPT CPU cap is a setting, not CPU time used.', html)

    def test_mpc_card_exposes_terminal_rollout_diagnosis(self):
        html=(Path(__file__).resolve().parents[1]/'raceline/optimizer_dashboard.html').read_text()
        self.assertIn('Last nonlinear rejection · decoded from bag',html)
        self.assertIn('Candidate corridor slack',html)
        self.assertIn('SQP iterations',html)
        self.assertIn('Full-horizon validation',html)

    def test_unity_lap_count_has_independent_height_and_no_clipping(self):
        html = (Path(__file__).resolve().parents[1]/'raceline/optimizer_dashboard.html').read_text()
        self.assertEqual(html.count('function renderMpc(data){'),1)
        self.assertNotIn('class="mpc-progress-label"',html)
        self.assertIn("mpcAppend(summary,top,quick,bar)",html)
        self.assertIn('mpc-summary-meta',html)
        self.assertIn("'Warm-up: '+mpcNum(m.warmup_lap_s)",html)
        self.assertIn('Warm-up not completed',html)
        self.assertIn('The rejection alone does not identify the cause',html)
        self.assertNotIn('The line may be too aggressive',html)
        self.assertIn("slice(0,1)",html)

    def test_http_endpoints_are_local_read_only_and_no_generic_file_server(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        with urlopen(url+'/api/snapshot') as response:
            self.assertEqual(json.load(response)['name'], self.root.name)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
        with urlopen(url+'/') as response:
            self.assertIn(b'Raceline optimizer', response.read())
        cases = [('/etc/passwd', None, 404), ('/stop', b'', 403),
                 ('/api/snapshot', None, 403)]
        for path, data, code in cases:
            headers = {'Origin': 'https://attacker.invalid'} if code == 403 else {}
            with self.assertRaises(HTTPError) as caught:
                urlopen(Request(url+path, data=data, headers=headers))
            self.assertEqual(caught.exception.code, code)

    def test_retry_endpoint_requires_same_origin_and_json(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        for origin in (None, 'https://attacker.invalid'):
            headers = {'Content-Type': 'application/json'}
            if origin:
                headers['Origin'] = origin
            with self.assertRaises(HTTPError) as caught:
                urlopen(Request(url+'/api/retry', data=b'{}', headers=headers))
            self.assertEqual(caught.exception.code, 403)
        with patch.object(self.dashboard, 'retry', return_value=dict(status='queued')) as retry:
            request = Request(url+'/api/retry', data=b'{"id":"aaaaaaaaaaaaaaaa"}',
                              headers={'Origin': url, 'Content-Type': 'application/json'})
            with urlopen(request) as response:
                self.assertEqual(response.status, 202)
                self.assertEqual(json.load(response), dict(status='queued'))
            retry.assert_called_once_with('aaaaaaaaaaaaaaaa')

    def test_autonomous_dashboard_refuses_same_origin_retry(self):
        (self.root/'search.json').write_text('{}')
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.dashboard))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}'
        with patch.object(self.dashboard, 'retry') as retry:
            request = Request(url+'/api/retry', data=b'{"id":"aaaaaaaaaaaaaaaa"}',
                              headers={'Origin': url, 'Content-Type': 'application/json'})
            with self.assertRaises(HTTPError) as caught:
                urlopen(request)
            self.assertEqual(caught.exception.code, 405)
            retry.assert_not_called()

    def test_retry_refuses_stopped_supervisor_and_invalid_candidates(self):
        with self.assertRaisesRegex(RuntimeError, 'supervisor'):
            self.dashboard.retry('a'*16)
        with patch('tools.raceline.optimizer_dashboard.validation_supervisor', return_value=True):
            with self.assertRaises(ValueError):
                self.dashboard.retry('../unsafe')
            with self.assertRaises(ValueError):
                self.dashboard.retry('a'*16)



if __name__ == '__main__':
    unittest.main()

def test_adaptive_corner_phase_is_visible():
    from pathlib import Path
    page=(Path(__file__).resolve().parents[1]/'raceline/optimizer_dashboard.html').read_text()
    assert 'Adaptive corner ' in page
    assert 'apex shift ' in page
    assert 'ADAPTIVE CORNER SEARCH' in page
