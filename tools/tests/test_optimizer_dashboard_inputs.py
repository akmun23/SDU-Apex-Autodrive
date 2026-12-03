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

import numpy as np

from tools.raceline.optimizer_dashboard import (
    Dashboard, INPUT_API, INPUT_HEADER, PGM_LIMIT, PRACTICE_MAP, handler_for, public_inputs,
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
    def __init__(self):
        self.phase, self.calls = 'empty', []
    def status(self):
        return dict(phase=self.phase, id=None if self.phase=='empty' else self.first,
            mode=None if self.phase=='empty' else 'cold', actions={'empty':[], 'ready':['start'],
            'running':['pause'], 'paused':['resume']}[self.phase], source_only=True,
            can_create=self.phase!='running',stage=None,best_lap_s=None,private='/not/public')
    def create(self,image,metadata,seed,*,expected_revision):
        if self.status()['id']!=expected_revision:
            raise RuntimeError('/not/public')
        self.calls.append((image,metadata,seed));self.phase='ready'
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
            best_lap_s=4.825,best_reserve_m=.006,milestones_wall_s={
                'first_valid':10.0,'within_1pct':30.0,'within_one_hold':44.0,'within_0_5pct':52.0}))
        self.assertEqual(result['best_lap_s'],4.825)
        self.assertEqual(result['milestones_wall_s'],{
            'first_valid':10.0,'within_1pct':30.0,'within_one_hold':44.0,'match_4_800':None})
        failure=public_inputs(dict(phase='failed',id='4'*32,mode='seeded',actions=[],source_only=True,
                                   stage='seed_rejected'))
        self.assertEqual(failure['stage'],'seed_rejected')
        self.assertIsNone(failure['best_lap_s'])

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
            'Content-Type':'application/octet-stream' if path.endswith('/prepare') else 'application/json'}
        h.update(headers or {})
        conn=HTTPConnection('127.0.0.1',self.port,timeout=4)
        try:
            conn.request('GET' if body is None else 'POST',path,body,h)
            response=conn.getresponse();data=response.read()
            return response.status,json.loads(data) if response.getheader('Content-Type')=='application/json' else data
        finally:
            conn.close()

    def prepare(self,data,rev=None,headers=None):
        return self.request(INPUT_API+'/prepare',data,rev,headers)

    def test_existing_viewer_has_no_implicit_input_controls(self):
        self.serve(None)
        self.assertEqual(self.request(),(200,{'configured':False}))
        self.assertEqual(self.prepare(bundle())[0],405)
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
        code,cold=self.prepare(bundle());self.assertEqual(code,201,cold)
        self.assertEqual((cold['phase'],cold['mode'],cold['best_lap_s']),('ready','cold',None))
        self.assertEqual(cold['actions'],['start'])
        old=cold['id'];pgm=PRACTICE_MAP.read_bytes();meta=PRACTICE_MAP.with_suffix('.yaml').read_bytes()
        for bad in (bundle(pgm,meta.replace(b'0.05',b'0.04')),bundle(pgm,meta,b'not an NPZ')):
            self.assertEqual(self.prepare(bad,old)[0],400)
            self.assertEqual(self.request()[1]['id'],old)
        code,seeded=self.prepare(bundle(pgm,meta,format_seed()),old)
        self.assertEqual(code,201,seeded)
        self.assertEqual((seeded['phase'],seeded['mode'],seeded['best_lap_s']),('ready','seeded',None))
        self.assertNotEqual(seeded['id'],old)
        self.assertEqual(self.prepare(bundle(),old)[0],409)
        self.assertEqual(self.request(INPUT_API+'/action',b'{"action":"start"}',old)[0],409)
        self.assertEqual(InputCampaignCatalog(folder).status()['id'],seeded['id'])
        self.assertEqual(len(list(folder.glob('run-*'))),2)
        self.assertEqual(list(folder.rglob('optimizer.json')),[])

    @unittest.skipUnless(shutil.which('node'),'Node needed to execute actual page script')
    def test_page_script_over_loopback_without_starting_production_solver(self):
        self.serve(InputCampaignCatalog(self.root/'dom'))
        # Exercise the actual JS handlers with a minimal DOM and real fetch/Blob
        # rather than search the HTML for labels. Not a visual browser test.
        js=r"""
const assert=require('node:assert/strict'),vm=require('node:vm');
const url=process.argv[1];const nodes=new Map();
function node(id){
 if(!nodes.has(id)){
  const classes=new Set(),handlers=new Map();
  nodes.set(id,{textContent:'',value:id==='inputSeedChoice'?'cold':'',files:[],disabled:false,dataset:{},
    handlers,addEventListener:(k,fn)=>handlers.set(k,fn),setAttribute(){},focus(){},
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
 const box=vm.createContext({document:{getElementById:node,querySelector:()=>node('main'),addEventListener(){}},
  window:{getSelection:()=>null,addEventListener(){}},fetch:local,Blob,setInterval(){},setTimeout,clearTimeout,console});
 const run=(s)=>vm.runInContext(s,box),tick=()=>new Promise(r=>setTimeout(r,10));
 run(html.split('<script>')[1].split('</script>')[0]);
 for(let i=0;i<100&&!run('inputHealthy');i++)await tick();
 assert(run('inputHealthy'));assert(node('main').classList.contains('inputs'));
 const hidden=id=>node(id).classList.contains('hidden'),clicked=id=>node(id).handlers.get('click')();
 assert(hidden('inputStart'));assert(node('inputPrepare').disabled);assert(!hidden('inputForm'));
 node('inputMapChoice').value='bundled';node('inputMapChoice').handlers.get('change')();
 assert(!node('inputPrepare').disabled);const first=clicked('inputPrepare');clicked('inputPrepare');await first;
 assert.equal(node('inputBadge').textContent,'Ready');assert(!hidden('inputStart'));
 assert.match(node('inputBest').textContent,/No verified/);
 assert(html.includes('4.825 s or faster'));
 assert.equal(node('inputOneHold').textContent,'Not reached');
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
