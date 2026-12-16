"""Plan a bounded speed/margin portfolio from outcomes already checked by a physical verifier."""
from dataclasses import dataclass,field
import math


@dataclass(frozen=True)
class Proof:
    ms:int
    extra_mm:float
    digest:str
    def __post_init__(self):
        if (type(self.ms) is not int or self.ms<=0 or not math.isfinite(self.extra_mm)
                or self.extra_mm<0 or not isinstance(self.digest,str) or len(self.digest)!=64
                or any(c not in '0123456789abcdef' for c in self.digest)):
            raise ValueError('invalid verified result')


@dataclass(frozen=True)
class Attempt:
    phase:str
    seed:str
    target_ms:int
    family:str
    fingerprint:str
    paid_s:float
    result:str
    proof:Proof|None=None


@dataclass
class Frontier:
    fastest:Proof
    min_margin_gain:float=.1
    phase:str='speed'
    margin:Proof|None=None
    coverage:dict=field(default_factory=dict)
    censored:set=field(default_factory=set)
    switched:bool=False
    margin_attempts:int=0
    reason:str='verified frontier'

    def explore_margin_after_floor(self):
        if self.phase!='speed' or self.switched:
            raise ValueError('margin exploration already scheduled')
        self.phase='margin';self.switched=True
        self.reason='proactive margin exploration at one-tick search floor; not a lower bound'

    def choices(self):
        return (self.fastest,) if self.margin is None else (self.fastest,self.margin)

    def update(self,a):
        if not (a.phase==self.phase and type(a.target_ms) is int and a.target_ms>0
                and math.isfinite(a.paid_s) and a.paid_s>0):
            raise ValueError('wrong phase, time, or effort')
        if a.result not in ('proved','resolved','censored','invalid') or ((a.proof is None)==(a.result=='proved')):
            raise ValueError('missing or unexpected verifier result')
        if a.proof is not None and a.proof.ms!=a.target_ms:
            raise ValueError('wrong proof target')
        if a.phase=='speed':
            if a.seed not in {p.digest for p in self.choices()} or a.target_ms>=self.fastest.ms:
                raise ValueError('invalid speed candidate')
            if a.proof is not None:
                self.fastest=a.proof
                self.margin=None;self.switched=False;self.margin_attempts=0
                self.coverage.clear();self.censored.clear()
                self.reason='faster proved'
                return
            # Distinct literal schedules from one parent may legitimately target
            # the same fastest representable tick, so target is not the identity.
            key=(a.seed,a.target_ms,a.fingerprint)
            if a.result=='resolved':
                self.coverage.setdefault(key,a.family)
            elif a.result=='censored':
                self.censored.add(key)
            if not self.switched and len(self.coverage)>=2 and len(set(self.coverage.values()))>=2:
                self.phase='margin';self.switched=True
                self.reason='two distinct paid speed attempts resolved without proof'
            return
        if a.target_ms!=self.fastest.ms or a.seed not in {p.digest for p in self.choices()}:
            raise ValueError('margin search must preserve exact lap time')
        self.margin_attempts+=1
        if a.proof is not None and a.proof.extra_mm >= max(p.extra_mm for p in self.choices())+self.min_margin_gain:
            self.margin=a.proof
            self.phase='speed'
            self.reason='retry speed from original and same-time margin parents'
        elif self.margin_attempts>=2:
            self.phase='speed'
            self.reason='bounded margin phase completed; keep original frontier'
