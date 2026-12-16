import unittest
from speed_margin_policy import Attempt, Frontier, Proof

class Switch(unittest.TestCase):
    def setUp(self):
        self.base=Proof(4798,.99,'a'*64)
        self.s=Frontier(self.base)
    def trial(self,family,fingerprint,result='resolved',proof=None,target=4797):
        self.s.update(Attempt('speed',self.base.digest,target,family,fingerprint,35.,result,proof))
    def test_censor_and_duplicate_no_plateau(self):
        self.trial('timing','a','censored')
        self.trial('timing','b')
        self.trial('alt','b')
        self.assertEqual(self.s.phase,'speed')
        self.trial('alt','c')
        self.assertEqual(self.s.phase,'margin')
    def test_same_time_gain_separate(self):
        self.trial('timing','a');self.trial('alt','b')
        alternative=Proof(4798,1.3,'b'*64)
        self.s.update(Attempt('margin',self.base.digest,4798,'shift','m',1.,'proved',alternative))
        self.assertEqual(self.s.choices(),(self.base,alternative))
        chosen=Proof(4797,1.1,'c'*64)
        self.s.update(Attempt('speed',alternative.digest,4797,'timing','n',.5,'proved',chosen))
        self.assertEqual(self.s.choices(),(chosen,))
        self.assertFalse(self.s.switched)
    def test_wrong_time_and_no_margin_loop(self):
        self.trial('timing','a');self.trial('alt','b')
        with self.assertRaises(ValueError):
            self.s.update(Attempt('margin',self.base.digest,4799,'shift','m',1.,'resolved'))
        self.s.update(Attempt('margin',self.base.digest,4798,'shift','m',1.,'resolved'))
        self.s.update(Attempt('margin',self.base.digest,4798,'shift','n',1.,'censored'))
        self.assertEqual(self.s.phase,'speed')
        self.trial('x','d');self.trial('y','e')
        self.assertEqual(self.s.phase,'speed')
