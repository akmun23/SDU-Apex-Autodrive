import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import optimizer_phase_search as s

class PhaseSearchTest(unittest.TestCase):
    def setUp(self):
        self.base=SimpleNamespace(ticks=(2,3),knots=np.zeros((3,21)),commands=np.zeros((2,2)),
            winding=-1,map_sha256='m',route_sha256='r',model_sha256='h')
        self.verified={'trace':np.zeros((6,21)),'extra_mm':.9}
        self.stashed=[]
        self.events=[]
        self.calls=[]
    def run_search(self, new_margin, defects, verifies, *, expire_at=None):
        road=SimpleNamespace(gates=[],footprint=None,winding=-1)
        t=[0.]
        def prove(w,*args,**kwargs):
            if expire_at=='proof' and t[0]==0.:
                t[0]=23.
                return {'trace':np.ones((5,21)),'extra_mm':.2}
            return verifies(w,*args,**kwargs)
        plant=SimpleNamespace(library='unused',prove=prove)
        def alternative(q,t,_,excluded,poll):
            key=str(len(self.calls))
            self.calls.append(set(excluded))
            return q,(1,3),dict(fingerprint=key)
        def margin(reference,verified,plant,authority,road,poll,budget,emit,store,workers):
            if new_margin is None:
                next(defects)  # Account for the unsuccessful margin probe.
                return None
            check=verifies(new_margin)
            store(new_margin,check)
            return new_margin,check

        def projection(z,kernel,road,poll,reserve,**kwargs):
            d=next(defects)
            if expire_at=='projection' and t[0]==0.:
                t[0]=21.5
                poll()
                self.fail('inner projection exceeded phase reserve')
            return z,{'stop':'proof reserve' if d else 'target local residual','log':[{'max_scaled':d}]}
        with patch.object(s.time,'monotonic',side_effect=lambda:t[0]),patch.object(s.ca,'external'),patch.object(s,'alternative_one_tick',side_effect=alternative), \
             patch.object(s,'LiteralPrefixKernel',return_value=SimpleNamespace(raw=None)), \
             patch.object(s,'condition',side_effect=lambda z,*_:(z,None)), \
             patch.object(s,'projection',side_effect=projection), \
             patch.object(s,'polish_margin',side_effect=margin), \
             patch.object(s,'cycle'),patch.object(s,'make_fixture',return_value='fast-witness'):
            return s.search_floor(self.base,self.verified,'a'*64,'weighted',1.,True,
                plant,None,road,lambda:None,lambda:150.,
                lambda kind,row:self.events.append((kind,row)),
                lambda w,p:self.stashed.append(w),lambda w,p:self.stashed.append(w),1)
    def test_margin_reopens_matched_speed_and_is_saved_first(self):
        new_proof={'trace':np.ones((6,21)),'extra_mm':1.3}
        fast_proof={'trace':np.ones((5,21)),'extra_mm':.2}
        candidate=SimpleNamespace(**vars(self.base))
        def verify(w,*_,**__):
            if w is candidate:return new_proof
            self.assertEqual(self.stashed,[candidate])
            return fast_proof
        improved,margin=self.run_search(candidate,iter([.1,.1,0]),verify)
        self.assertEqual(improved,('fast-witness',fast_proof))
        self.assertIs(margin[0],candidate)
        self.assertIs(margin[1],new_proof)
        self.assertEqual(self.calls,[{'weighted'},{'weighted','0'},{'weighted','0'}])
        self.assertEqual([r['phase'] for k,r in self.events if k=='phase'],['margin','speed'])
    def test_valid_speed_witness_survives_timeout_on_second_parent(self):
        candidate=SimpleNamespace(**vars(self.base))
        new_proof={'trace':np.ones((6,21)),'extra_mm':1.3}
        fast_proof={'trace':np.ones((5,21)),'extra_mm':.2}
        def verify(w,*_,**__):
            if w is candidate:return new_proof
            if 'fast-witness' in self.stashed:raise TimeoutError('budget while checking second parent')
            return fast_proof
        improved,_=self.run_search(candidate,iter([.1,0,0]),verify)
        self.assertEqual(self.stashed,[candidate,'fast-witness'])
        self.assertEqual(improved,('fast-witness',fast_proof))

    def test_censored_attempts_do_not_claim_bound_and_can_switch(self):
        improved,margin=self.run_search(None,iter([.1,.1,.1,.1,.1]),None)
        self.assertIsNone(improved)
        self.assertIsNone(margin)
        phases=[r for k,r in self.events if k=='phase']
        self.assertIn('not a lower bound',phases[0]['reason'])
        self.assertEqual(phases[1]['phase'],'speed')
        self.assertEqual(self.calls,[{'weighted'},{'weighted','0'},{'weighted','0','1'},{'weighted','0','1','2'}])
    def test_completed_but_late_proof_is_not_published(self):
        improved,_=self.run_search(None,iter([0,.1,.1,.1,.1]),None,expire_at='proof')
        self.assertIsNone(improved)
        self.assertFalse(self.stashed)
        self.assertEqual(self.events[0][1]['outcome'],'censored')

    def test_inner_projection_respects_arm_reserve(self):
        improved,_=self.run_search(None,iter([0,.1,.1,.1,.1]),None,expire_at='projection')
        self.assertIsNone(improved)
        self.assertFalse(self.stashed)
        self.assertEqual(self.events[0][1]['outcome'],'censored')

    def test_margin_polish_promotes_more_than_once_without_changing_clock(self):
        road=SimpleNamespace(gates=[],footprint=None,winding=-1)
        stage1=SimpleNamespace(**vars(self.base))
        stage2=SimpleNamespace(**vars(self.base))
        cases=iter((stage2,None,None,None))
        proved=iter(({'trace':np.ones((6,21)),'extra_mm':1.3},
                     {'trace':np.ones((6,21))*2.,'extra_mm':1.7}))
        plant=SimpleNamespace(library='unused',prove=lambda *_,**__:next(proved))
        with patch.object(s.time,'monotonic',return_value=0.),\
             patch.object(s,'rigid_margin_candidate',return_value=stage1),\
             patch.object(s,'LiteralPrefixKernel',return_value=None),\
             patch.object(s,'projection',side_effect=lambda z,*_,**__:(z,{'stop':'resolved','log':[{'max_scaled':0.}]})),\
             patch.object(s,'make_fixture',side_effect=lambda *_,**__:next(cases,None)):
            best=s.polish_margin(self.base,self.verified,plant,None,road,lambda:None,45.,
                  lambda *_:None,lambda w,p:self.stashed.append(p['extra_mm']),1)
        self.assertEqual(self.stashed,[1.3,1.7])
        self.assertIs(best[0],stage2)

if __name__=='__main__':unittest.main()
