from dataclasses import replace
import hashlib
import numpy as np
import pytest
from raceline_optimizer.search.drafts import CandidateID,load_draft,save_draft


def state():
    ns=(5,7,9)
    q=np.zeros((len(ns),23),dtype='<f8')
    q[:,3]=.8
    q[:,22]=.03
    fid=hashlib.sha256(np.array(ns,dtype='<i8').tobytes()).hexdigest()
    ident=CandidateID('a'*64,'b'*64,'c'*64,'d'*64,fid,sum(ns))
    return q,ns,ident


def test_pending_state_roundtrip_never_treated_as_another_candidate(tmp_path):
    q,ns,ident=state()
    path=tmp_path/'orbit.pending.npz'
    save_draft(path,ident,q,ns)
    got,ticks=load_draft(path,ident)
    assert np.array_equal(q,got) and ticks==ns
    with pytest.raises(ValueError):
        load_draft(path,replace(ident,parent='e'*64))
    with pytest.raises(ValueError):
        save_draft(tmp_path/'verified.npz',ident,q,ns)


def test_rejected_shape_or_timing_leaves_existing_checkpoint_intact(tmp_path):
    q,ns,ident=state()
    path=tmp_path/'orbit.pending.npz'
    save_draft(path,ident,q,ns)
    old=path.read_bytes()
    with pytest.raises(ValueError):
        save_draft(path,ident,q,tuple(reversed(ns)))
    with pytest.raises(ValueError):
        save_draft(path,ident,q[:-1],ns)
    with pytest.raises(ValueError):
        save_draft(path,ident,q,np.asarray(ns,dtype=float))
    assert path.read_bytes()==old and len(list(tmp_path.iterdir()))==1
