"""HTTP integration with a fake local backend; no physics or process launch."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from PIL import Image

from tools.raceline.optimizer_dashboard import Dashboard, SESSION_API, handler_for, session_backend


class FixtureSession:
    def __init__(self, root):
        self.workspace = root/'campaign'
        self.map_path = root/'track.pgm'
        Image.new('L',(8,8),255).save(self.map_path)
        self.map_path.with_suffix('.yaml').write_text('resolution: 0.1\norigin: [0, 0, 0]\n')
        self.state='idle'
        self.reason='not_started'
        self.actions=[]
        self.bad_status=False
        self.bad_action=False

    def status(self):
        if self.bad_status:
            raise OSError('/private/session/config.json')
        return dict(state=self.state, reason=self.reason, updated_at=None, secret='/private/file',
            campaign=dict(turns=0,track='practice',best_lap_s=4.8,best_reserve_m=.010,
                          stop_reason=None,
                          next_decision=dict(kind='shorter',count=191,reason='cheap-first-shorter',private='/hidden')),
            capabilities=dict(start=self.state=='idle',pause=self.state=='running',resume=self.state=='paused'))

    def action(self,name):
        if self.bad_action:
            raise OSError('/private/session/config.json')
        enabled=self.status()['capabilities'][name]
        if not enabled:
            raise session_backend().SessionConflict('/private/state.json')
        self.actions.append(name)
        self.state,self.reason={
          'start':('running','offline_search_running'),'pause':('paused','paused_at_checkpoint'),
          'resume':('running','offline_search_running')}[name]
        return self.status()

    def best_evidence(self):
        return None


class OptimizerSessionHttpTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.session=FixtureSession(self.root)

    def host(self, dashboard):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(dashboard))
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port=server.server_port
        self.url=f'http://127.0.0.1:{self.port}'

    def request(self,*, path=SESSION_API,method='GET',body=None,headers=None):
        conn=HTTPConnection('127.0.0.1',self.port,timeout=5.)
        try:
            conn.request(method,path,body,headers or {})
            r=conn.getresponse()
            payload=r.read()
            if r.getheader('Content-Type')=='application/json':
                payload=json.loads(payload)
            return r.status,payload
        finally:
            conn.close()

    def post(self,name,headers=None):
        return self.request(path=SESSION_API+'/action',method='POST',
            body=json.dumps(dict(action=name)),
            headers={'Origin':self.url,'Content-Type':'application/json',**(headers or {})})

    def test_viewer_without_opt_in_remains_read_only(self):
        root=self.root/'legacy'
        root.mkdir()
        (root/'search.json').write_text('{"schema":"sdu-apex-autonomous-search/v1"}')
        self.host(Dashboard(root))
        self.assertEqual(self.request(),(200,{'configured':False}))
        self.assertEqual(self.post('start')[0],405)
        self.assertEqual(self.request(path='/api/snapshot')[1]['mode'],'autonomous')

    def test_managed_lifecycle_and_map_before_solver_workspace_exists(self):
        self.host(Dashboard(self.session.workspace,self.session))
        self.assertFalse(self.session.workspace.exists())
        self.assertEqual(self.request(path='/api/snapshot')[1]['mode'],'managed')
        self.assertEqual(self.request(path='/map.png')[0],200)
        http,view=self.request()
        self.assertEqual((http,view['state'],view['capabilities']['start']),(200,'idle',True))
        self.assertNotIn('private',json.dumps(view))
        self.assertFalse(view['global_optimum_proven'])
        self.assertEqual(self.post('start')[1]['state'],'running')
        self.assertEqual(self.post('start')[0],409)
        self.assertEqual(self.post('pause')[1]['state'],'paused')
        self.assertEqual(self.post('resume')[1]['state'],'running')
        self.assertEqual(self.session.actions,['start','pause','resume'])
        self.assertFalse(self.session.workspace.exists())

    def test_action_rejects_cross_origin_host_and_unknown_work(self):
        self.host(Dashboard(self.session.workspace,self.session))
        for headers in ({'Origin':'https://example.invalid'}, {'Origin':''},
                        {'Host':f'example.invalid:{self.port}'},
                        {'Origin':f'http://localhost:{self.port}'},
                        {'Sec-Fetch-Site':'cross-site'}):
            self.assertEqual(self.post('start',headers)[0],403)
        h={'Origin':self.url,'Content-Type':'application/json'}
        for bad in (b'{}',b'[]',b'{"action":"launch"}',b'{"action":"start","output":"/tmp"}',
                    b'{"action":"start","action":"start"}',b' '*129,b'{"action":false}'):
            self.assertEqual(self.request(path=SESSION_API+'/action',method='POST',body=bad,headers=h)[0],400)
        self.assertEqual(self.post('start',{'Content-Type':'text/plain'})[0],400)
        self.assertEqual(self.request(path=SESSION_API+'?path=/tmp')[0],404)
        self.assertEqual(self.request(path=SESSION_API+'/action')[0],404)
        self.assertEqual(self.session.actions,[])

    def test_unavailable_backend_never_exposes_private_path(self):
        self.host(Dashboard(self.session.workspace,self.session))
        self.session.bad_status=True
        self.session.bad_action=True
        for result in (self.request(),self.post('start')):
            self.assertEqual(result[0],503)
            self.assertNotIn('/private',json.dumps(result[1]))

    def test_observed_turn_is_not_used_to_forge_a_certificate(self):
        self.host(Dashboard(self.session.workspace,self.session))
        self.session.workspace.mkdir()
        (self.session.workspace/'turn-00.json').write_text(json.dumps(
            dict(accepted=dict(lap_s=3.01,slack=.4),turn=dict(kind='shorter',count=120))))
        _,status=self.request()
        self.assertEqual(status['campaign']['best_lap_s'],4.8)
        self.assertEqual(status['progress']['attempts'],[])
        self.assertEqual(self.request(path='/download/validation.json')[0],503)


if __name__=='__main__':
    unittest.main()
