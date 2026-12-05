"""Loopback HTTP contracts for dashboard input and warm-session workflows."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np
from PIL import Image

from tools.raceline.optimizer_dashboard import (
    Dashboard, INPUT_API, INPUT_HEADER, PGM_LIMIT, PRACTICE_MAP, SESSION_API,
    handler_for, session_backend,
)
from raceline_optimizer.optimizer_input_catalog import InputCampaignCatalog


def bundle(image=b'', metadata=b'', seed=b''):
    return INPUT_HEADER.pack(b'RCI1',len(image),len(metadata),len(seed))+image+metadata+seed


def format_seed():
    # Structurally valid command data, NOT a valid lap or accepted seed.
    f = io.BytesIO()
    np.savez(f, schema='production-command-ocp/v1', dt_s=.025,
             controls=np.vstack([np.zeros(30),np.full(30,.2)]),state=np.zeros((21,31)))
    return f.getvalue()


class FakeCatalog:
    """Lifecycle plumbing only; a transport test must never run the real solver."""
    first = '1'*32
    route = 'a'*64
    def __init__(self):
        self.phase, self.calls = 'empty', []
        self.multiple = False
        self.direction = None
    def preview(self,image,metadata):
        count=2 if self.multiple else 1
        return dict(routes=[dict(id=k*64, length_m=13.0,
                    preview=[[q,0],[q+2,1],[q+3,0]]) for q,k in enumerate('ab'[:count])],
                    selected_route_id=self.route) # bad proposed default must be ignored on multiple
    def status(self):
        return dict(phase=self.phase, id=None if self.phase=='empty' else self.first,
            mode=None if self.phase=='empty' else 'cold', actions={'empty':[], 'ready':['start'],
            'running':['pause'], 'paused':['resume']}[self.phase], source_only=True,
            can_create=self.phase!='running',stage=None,best_lap_s=None,private='/not/public',
            direction=self.direction,selected_route_id=self.route if self.direction else None)
    def create(self,image,metadata,seed,*,expected_revision,route_id,direction):
        if self.status()['id']!=expected_revision:
            raise RuntimeError('/not/public')
        if route_id not in {r['id'] for r in self.preview(image,metadata)['routes']}:
            raise ValueError('/not/public')
        self.calls.append((image,metadata,seed));self.phase='ready';self.direction=direction
        return self.status()
    def action(self,name,*,expected_revision):
        s=self.status()
        if s['id']!=expected_revision or name not in s['actions']:
            raise RuntimeError('/not/public')
        self.calls.append(name)
        self.phase={'start':'running','pause':'paused','resume':'running'}[name]
        return self.status()


class InputHttp(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def serve(self,inputs):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(Dashboard(self.root,inputs=inputs)))
        threading.Thread(target=lambda:server.serve_forever(.025),daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port=server.server_port
        self.origin=f'http://127.0.0.1:{self.port}'

    def request(self,path=INPUT_API,body=None,rev=None,headers=None):
        h={} if body is None else {'Origin':self.origin,'If-Match':f'"{rev or "empty"}"',
            'Content-Type':'application/octet-stream' if path.endswith(('/prepare','/preview')) else 'application/json'}
        h.update(headers or {})
        conn=HTTPConnection('127.0.0.1',self.port,timeout=4)
        try:
            conn.request('GET' if body is None else 'POST',path,body,h)
            response=conn.getresponse();data=response.read()
            return response.status,json.loads(data) if response.getheader('Content-Type')=='application/json' else data
        finally:
            conn.close()

    def prepare(self,data,rev=None,headers=None,*,route=None,direction='clockwise'):
        return self.request(INPUT_API+'/prepare',data,rev,
            {'X-Optimizer-Route':route or FakeCatalog.route,
             'X-Optimizer-Direction':direction,**(headers or {})})
    def preview(self,data,headers=None):
        return self.request(INPUT_API+'/preview',data,headers=headers)

    def test_existing_viewer_has_no_implicit_input_controls(self):
        self.serve(None)
        self.assertEqual(self.request(),(200,{'configured':False}))
        self.assertEqual(self.prepare(bundle())[0],405)
        self.assertEqual(self.preview(bundle())[0],405)
        self.assertEqual(self.request(INPUT_API+'/action',b'{"action":"start"}')[0],405)

    def test_checked_framing_origin_and_fixed_action_allowlist(self):
        cat=FakeCatalog();self.serve(cat)
        cold=bundle()
        for headers in ({'Origin':'https://example.invalid'},{'Sec-Fetch-Site':'cross-site'},
                        {'Origin':f'http://localhost:{self.port}'}):
            self.assertEqual(self.prepare(cold,headers=headers)[0],403)
        self.assertEqual(self.prepare(cold,headers={'If-Match':'nonsense'})[0],428)
        self.assertEqual(self.prepare(cold,headers={'Content-Type':'text/plain'})[0],400)
        for data in (b'',b'bad',cold+b'extra',bundle(b'abc'),bundle(b'',b'yaml'),
                     INPUT_HEADER.pack(b'RCI1',PGM_LIMIT+1,1,1),b'???1'+cold[4:]):
            self.assertEqual(self.prepare(data)[0],400)
        self.assertEqual(self.prepare(cold,headers={'Content-Length':'9000000'})[0],413)
        self.assertEqual(self.prepare(cold,headers={'X-Optimizer-Direction':''})[0],400)
        self.assertEqual(self.prepare(cold,headers={'X-Optimizer-Route':'/tmp/route'})[0],400)
        self.assertEqual(self.preview(bundle(seed=b'extraneous'))[0],400)
        self.assertEqual(self.preview(cold,headers={'Origin':'https://example.invalid'})[0],403)
        self.assertEqual(self.preview(cold)[1]['selected_route_id'],cat.route)
        self.assertEqual(cat.calls,[])
        view=self.prepare(cold)[1];self.assertEqual(view['phase'],'ready')
        self.assertNotIn('private',view)
        image,metadata,seed=cat.calls[0]
        self.assertEqual((image,metadata,seed),(PRACTICE_MAP.read_bytes(),
                         PRACTICE_MAP.with_suffix('.yaml').read_bytes(),None))
        for bad in (b'{"action":"shell"}',b'["action","start"]',b'{"action":"start","path":"/tmp"}',
                    b'{"action":"start","action":"start"}',b'{}',b'no',b'{"action":true}'):
            self.assertEqual(self.request(INPUT_API+'/action',bad,cat.first)[0],400)
        self.assertEqual(self.request(INPUT_API+'/action',b'{"action":"start"}',rev='2'*32)[0],409)
        for name,state in [('start','running'),('pause','paused'),('resume','running')]:
            code,row=self.request(INPUT_API+'/action',json.dumps({'action':name}).encode(),cat.first)
            self.assertEqual((code,row['phase']),(200,state))
        self.assertEqual(cat.calls[1:],['start','pause','resume'])
        for path in ('/map.png','/api/track','/download/raceline.csv',INPUT_API+'?path=x'):
            self.assertEqual(self.request(path)[0],404)
        self.assertEqual(self.request('/api/retry',b'{}')[0],405)
        self.assertNotIn(str(self.root),str(self.request('/api/health')[1]))

    def test_real_bundled_cold_upload_seed_and_distinct_persistent_revisions(self):
        folder=self.root/'runs';self.serve(InputCampaignCatalog(folder))
        self.assertEqual((self.request()[1]['phase'],self.request()[1]['actions']),('empty',[]))
        code,routes=self.preview(bundle());self.assertEqual(code,200,routes)
        route=routes['selected_route_id'];self.assertIsNotNone(route)
        code,cold=self.prepare(bundle(),route=route);self.assertEqual(code,201,cold)
        self.assertEqual((cold['phase'],cold['mode'],cold['best_lap_s']),('ready','cold',None))
        self.assertEqual(cold['actions'],['start'])
        old=cold['id'];pgm=PRACTICE_MAP.read_bytes();meta=PRACTICE_MAP.with_suffix('.yaml').read_bytes()
        for bad in (bundle(pgm,meta.replace(b'trinary',b'bad')),bundle(pgm,meta,b'not an NPZ')):
            self.assertEqual(self.prepare(bad,old,route=route)[0],400)
            self.assertEqual(self.request()[1]['id'],old)
        code,seeded=self.prepare(bundle(pgm,meta,format_seed()),old,route=route)
        self.assertEqual(code,201,seeded)
        self.assertEqual((seeded['phase'],seeded['mode'],seeded['best_lap_s']),('ready','seeded',None))
        self.assertNotEqual(seeded['id'],old)
        self.assertEqual(self.prepare(bundle(),old,route=route)[0],409)
        self.assertEqual(self.request(INPUT_API+'/action',b'{"action":"start"}',old)[0],409)
        self.assertEqual(InputCampaignCatalog(folder).status()['id'],seeded['id'])
        self.assertEqual(len(list(folder.glob('run-*'))),2)
        self.assertEqual(list(folder.rglob('optimizer.json')),[])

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

    def test_observed_turn_is_not_used_to_forge_a_certificate(self):
        self.host(Dashboard(self.session.workspace,self.session))
        self.session.workspace.mkdir()
        (self.session.workspace/'turn-00.json').write_text(json.dumps(
            dict(accepted=dict(lap_s=3.01,slack=.4),turn=dict(kind='shorter',count=120))))
        _,status=self.request()
        self.assertEqual(status['campaign']['best_lap_s'],4.8)
        self.assertEqual(status['progress']['attempts'],[])
        self.assertEqual(self.request(path='/download/validation.json')[0],503)
