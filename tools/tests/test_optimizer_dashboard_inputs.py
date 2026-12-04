"""Loopback HTTP and real page-script checks. Never start the production solver."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from tools.raceline.optimizer_dashboard import (
    Dashboard, INPUT_API, INPUT_HEADER, PGM_LIMIT, PRACTICE_MAP, handler_for, public_inputs, public_route_preview,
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
    def test_exact_source_milestone_is_forwarded_without_legacy_half_percent(self):
        result=public_inputs(dict(phase='finished',id='3'*32,mode='cold',actions=[],source_only=True,
            best_lap_s=4.825,best_reserve_m=.006,direction='clockwise',selected_route_id=FakeCatalog.route,
            practice_reference=True,milestones_wall_s={
                'first_valid':10.0,'within_1pct':30.0,'within_one_hold':44.0,'within_0_5pct':52.0}))
        self.assertEqual(result['best_lap_s'],4.825)
        self.assertEqual(result['milestones_wall_s'],{
            'first_valid':10.0,'within_1pct':30.0,'within_one_hold':44.0,'match_4_800':None})
        failure=public_inputs(dict(phase='failed',id='4'*32,mode='seeded',actions=[],source_only=True,
                                   stage='seed_rejected'))
        self.assertEqual(failure['stage'],'seed_rejected')
        self.assertIsNone(failure['best_lap_s'])

    def test_generic_and_unconfigured_runs_cannot_offer_practice_milestones_or_start(self):
        generic=dict(phase='ready',id='3'*32,mode='cold',actions=['start'],
            source_only=True,direction='counterclockwise',selected_route_id=FakeCatalog.route,
            practice_reference=True,milestones_wall_s={'first_valid':3.0,'match_4_800':123.0})
        self.assertEqual(public_inputs(generic)['milestones_wall_s'],{'first_valid':3.0})
        self.assertEqual(public_inputs(generic)['actions'],['start'])
        self.assertEqual(public_inputs(dict(generic,direction=None))['actions'],[])
        self.assertEqual(public_inputs(dict(generic,selected_route_id=None))['actions'],[])
        with self.assertRaises(ValueError):
            public_route_preview({'routes':[dict(id=FakeCatalog.route,length_m=5,
                         preview=[[0,0],[1,1],[float('nan'),1]])],'selected_route_id':FakeCatalog.route})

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

    def test_real_large_preview_hands_off_geometry_once(self):
        from raceline_optimizer import optimizer_map_routes
        y, x = np.indices((1024, 1024), dtype=np.int32)
        d = np.hypot((y-512)*.04, (x-512)*.04)
        pgm = b'P5\n1024 1024\n255\n' + np.where(
            (12.5 < d) & (d < 16.2), 254, 0).astype(np.uint8).tobytes()
        yaml = json.dumps(dict(image='large-loop.pgm', mode='trinary', resolution=.04,
                               origin=[-20.48,-20.48,0.], negate=0,
                               free_thresh=.25, occupied_thresh=.65)).encode()
        self.serve(InputCampaignCatalog(self.root/'handoff'))
        data = bundle(pgm, yaml)
        with patch.object(optimizer_map_routes, 'prepare_map',
                          wraps=optimizer_map_routes.prepare_map) as prepare:
            code, view = self.preview(data)
            self.assertEqual(code, 200, view)
            route = view['selected_route_id']
            self.assertIsNotNone(route)
            self.assertEqual(prepare.call_count, 1)
            code, first = self.prepare(data, route=route, direction='counterclockwise')
            self.assertEqual(code, 201, first)
            self.assertEqual(first['selected_route_id'], route)
            self.assertEqual(first['direction'], 'counterclockwise')
            self.assertEqual(prepare.call_count, 1)
            code, second = self.prepare(data, rev=first['id'], route=route)
            self.assertEqual(code, 201, second)
            self.assertEqual(prepare.call_count, 2)  # consumed on the first create
        self.assertEqual(list(self.root.rglob('optimizer.json')), [])

    def test_novel_map_can_preview_and_prepare_without_bundled_identity(self):
        # Synthetic 8x8 m annular drive surface, distinct from both repository maps.
        y,x=np.ogrid[:160,:160];r=(x-79.5)**2+(y-79.5)**2
        pixels=np.where((38**2 <= r)&(r <= 61**2),254,0).astype(np.uint8)
        pgm=b'P5\n160 160\n255\n'+pixels.tobytes()
        yaml=PRACTICE_MAP.with_suffix('.yaml').read_bytes().replace(
            b'practice.pgm',b'annulus.pgm').replace(b'[-3.68, -8.49, 0]',b'[-4.0, -4.0, 0]')
        self.serve(InputCampaignCatalog(self.root/'new'))
        code,preview=self.preview(bundle(pgm,yaml));self.assertEqual(code,200,preview)
        self.assertTrue(preview['routes'])
        route=preview['selected_route_id'] or preview['routes'][0]['id']
        self.assertEqual(self.request()[1]['phase'],'empty')
        changed=yaml.replace(b'0.05',b'0.045')
        self.assertEqual(self.prepare(bundle(pgm,changed),route=route,direction='counterclockwise')[0],400)
        code,view=self.prepare(bundle(pgm,yaml),route=route,direction='counterclockwise')
        self.assertEqual(code,201,view)
        self.assertEqual((view['direction'],view['practice_reference'],view['selected_route_id']),
                         ('counterclockwise',False,route))
        self.assertIsNone(view['best_lap_s'])
        self.assertEqual(list(self.root.rglob('optimizer.json')),[])

    def test_preview_offers_no_implicit_choice_for_multiple_routes_or_open_path(self):
        y,x=np.ogrid[:160,:320]
        a=(x-79.5)**2+(y-79.5)**2
        b=(x-239.5)**2+(y-79.5)**2
        rings=(38**2 <= a)&(a <= 61**2) | (38**2 <= b)&(b <= 61**2)
        header=b'P5\n320 160\n255\n'
        yaml=PRACTICE_MAP.with_suffix('.yaml').read_bytes().replace(b'practice.pgm',b'two-rings.pgm')
        self.serve(InputCampaignCatalog(self.root/'routes'))
        data=bundle(header+np.where(rings,254,0).astype(np.uint8).tobytes(),yaml)
        code,options=self.preview(data);self.assertEqual(code,200,options)
        self.assertEqual(len(options['routes']),2)
        self.assertIsNone(options['selected_route_id'])
        open_path=bundle(header+np.where((y>63)&(y<97)&(x>16)&(x<303),254,0).astype(np.uint8).tobytes(),yaml)
        code,none=self.preview(open_path);self.assertEqual(code,200,none)
        self.assertEqual(none['routes'],[])
        self.assertEqual(self.prepare(open_path,route=options['routes'][0]['id'])[0],400)
        self.assertEqual(self.request()[1]['phase'],'empty')
        self.assertEqual(list(self.root.rglob('optimizer.json')),[])

    @unittest.skipUnless(shutil.which('node'),'Node needed to execute actual page script')
    def test_page_script_over_loopback_without_starting_production_solver(self):
        fixture=FakeCatalog();fixture.multiple=True;self.serve(fixture)
        # Exercise the actual JS handlers with a minimal DOM and real fetch/Blob
        # rather than search the HTML for labels. Not a visual browser test.
        js=r"""
const assert=require('node:assert/strict'),vm=require('node:vm');
const url=process.argv[1];const nodes=new Map();
function node(id){
 if(!nodes.has(id)){
  const classes=new Set(),handlers=new Map();
  nodes.set(id,{textContent:'',value:id==='inputSeedChoice'?'cold':'',files:[],disabled:false,dataset:{},
    children:[],handlers,addEventListener:(k,fn)=>handlers.set(k,fn),setAttribute(){},focus(){},
    append(child){this.children.push(child);},replaceChildren(){this.children=[];},
    classList:{add:k=>classes.add(k),remove:k=>classes.delete(k),
     toggle:(k,b)=>b?classes.add(k):classes.delete(k),contains:k=>classes.has(k)}});
 }return nodes.get(id);
}
(async()=>{
 const html=await(await fetch(url)).text(),req=[];
 async function local(path,opts={}){
  const init={...opts,headers:{...(opts.headers||{}),...(opts.method==='POST'?{Origin:url}:{})}};
  req.push([path,opts.method]);return fetch(url+path,init);
 }
 let last=0;
 const box=vm.createContext({document:{getElementById:node,querySelector:()=>node('main'),addEventListener(){},
  createElement:()=>node('option-'+(++last)),createElementNS:()=>node('svg-'+(++last))},
  window:{getSelection:()=>null,addEventListener(){}},fetch:local,Blob,setInterval(){},setTimeout,clearTimeout,console});
 const run=(s)=>vm.runInContext(s,box),tick=()=>new Promise(r=>setTimeout(r,10));
 run(html.split('<script>')[1].split('</script>')[0]);
 for(let i=0;i<100&&!run('inputHealthy');i++)await tick();
 assert(run('inputHealthy'));assert(node('main').classList.contains('inputs'));
 const hidden=id=>node(id).classList.contains('hidden'),clicked=id=>node(id).handlers.get('click')();
 assert(hidden('inputStart'));assert(node('inputPrepare').disabled);assert(!hidden('inputForm'));
 node('inputMapChoice').value='bundled';node('inputMapChoice').handlers.get('change')();
 assert(!node('inputPreview').disabled);assert(node('inputPrepare').disabled);
 await clicked('inputPreview');
 assert.equal(node('inputRouteChoice').value,'');
 assert.equal(node('inputRoutePreview').children.length,2);
 assert(node('inputPrepare').disabled);
 node('inputRouteChoice').value='b'.repeat(64);node('inputRouteChoice').handlers.get('change')();
 assert(node('inputPrepare').disabled);
 node('inputDirection').value='counterclockwise';node('inputDirection').handlers.get('change')();
 assert(!node('inputPrepare').disabled);const first=clicked('inputPrepare');clicked('inputPrepare');await first;
 assert.equal(node('inputBadge').textContent,'Ready');assert(!hidden('inputStart'));
 assert.match(node('inputBest').textContent,/No verified/);
 assert(html.includes('4.825 s or faster'));
 assert(hidden('inputReference'));assert.equal(node('inputOneHold').textContent,'Not reached');
 assert.equal(req.filter(([p])=>p.endsWith('/prepare')).length,1);
 clicked('inputNew');assert(hidden('inputStart'));assert(!hidden('inputForm'));
 node('inputMapChoice').value='files';node('inputSeedChoice').value='seeded';
 node('inputSeedChoice').handlers.get('change')();
 assert(!hidden('inputMapFiles')&&!hidden('inputSeedFile'));assert(node('inputPrepare').disabled);
 clicked('inputCancel');assert(hidden('inputForm')&&!hidden('inputStart'));
 assert(!req.some(([p])=>p.endsWith('/action')));
})().catch(err=>{console.error(err);process.exitCode=1;});
"""
        result=subprocess.run([shutil.which('node'),'-e',js,self.origin],capture_output=True,
                              text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(list(self.root.rglob('optimizer.json')),[])
