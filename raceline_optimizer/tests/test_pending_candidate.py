from dataclasses import replace
import hashlib
import numpy as np
import pytest
from optimizer_pending_candidate import CandidateID,load_draft,save_draft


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


def test_corrupt_mismatched_policy_and_bad_float_state_rejected(tmp_path):
    from zipfile import BadZipFile
    q,ns,ident=state()
    path=tmp_path/'orbit.pending.npz'
    save_draft(path,ident,q,ns)
    with pytest.raises(ValueError):
        load_draft(path,replace(ident,policy='other'))
    with pytest.raises(ValueError):
        load_draft(path,replace(ident,model='f'*64))
    with pytest.raises(ValueError):
        load_draft(path,replace(ident,target_ms=ident.target_ms+1))
    q[0,0]=np.inf
    with pytest.raises(ValueError):
        save_draft(path,ident,q,ns)
    q[0,0]=0.
    q[0,22]=0.
    with pytest.raises(ValueError):
        save_draft(path,ident,q,ns)
    path.write_bytes(b'not compressed numpy data')
    with pytest.raises((ValueError,BadZipFile)):
        load_draft(path,ident)


def test_same_clock_margin_families_do_not_share_a_draft(tmp_path):
    from optimizer_pending_candidate import margin_draft_spec,matching_margin_drafts
    q,ns,ident=state()
    family,sector,gain='regional',2,.5
    i,name=margin_draft_spec(ident.model,ident.map,ident.route,ident.parent,ns,family,sector,gain)
    other,other_name=margin_draft_spec(ident.model,ident.map,ident.route,ident.parent,ns,'floor',None,.5)
    assert i.fingerprint==other.fingerprint and i.policy!=other.policy and name!=other_name
    save_draft(tmp_path/name,i,q,ns)
    # An artifact renamed by hand must not be interpreted under another goal.
    (tmp_path/other_name).write_bytes((tmp_path/name).read_bytes())
    matches=list(matching_margin_drafts(tmp_path,model=ident.model,map_sha=ident.map,
                                        route=ident.route,parent=ident.parent,ticks=ns))
    assert len(matches)==1 and matches[0][:3]==(family,sector,gain)
    assert np.array_equal(matches[0][3],q)


def test_direct_drafts_prioritize_smallest_positive_cut_with_stable_tiebreak(tmp_path):
    from optimizer_pending_candidate import direct_draft_spec,matching_direct_drafts

    model,map_sha,route,parent=('a'*64,'b'*64,'c'*64,'d'*64)
    q=np.zeros((5,23),dtype='<f8');q[:,3]=.8;q[:,22]=.03
    recorded={}
    for ticks in ((200,200,200,200,198),(199,200,200,200,200),
                  (200,200,200,200,199),(200,200,200,200,200),
                  (201,200,200,200,200)):
        ident,name=direct_draft_spec(model,map_sha,route,parent,ticks)
        save_draft(tmp_path/name,ident,q,ticks)
        recorded[ticks]=ident.fingerprint
    candidates=list(matching_direct_drafts(tmp_path,model=model,map_sha=map_sha,route=route,
                                          parent=parent,parent_ms=1001,poll=lambda:None))
    assert [target for target,_,_,_ in candidates]==[1000,999,999,998]
    tied=[recorded[ticks] for target,_,ticks,_ in candidates if target==999]
    assert tied==sorted(tied)
