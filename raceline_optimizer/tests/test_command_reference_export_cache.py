from pathlib import Path

import numpy as np
import pytest

import command_ocp as ocp
from map_track import MapGrid


def seed(dst):
    t=np.arange(51)*2.*np.pi/50.
    x=np.zeros((21,51));x[:2]=np.stack((np.cos(t),np.sin(t)))
    x[2]=t;x[3]=3.;cmd=np.array([[.15,-.1],[.3,.32]])
    np.savez_compressed(dst,state=x,commands=cmd,dt_s=.001)


def grid0():
    return MapGrid(np.ones((100,100)),np.ones((100,100),dtype=bool),.05,
                   np.array([-2.5,-2.5]),.0,np.full((100,100),.10))


def encode(path,grid,folder):
    folder.mkdir()
    return ocp.export_reference(path,grid,folder)


def test_same_exact_trace_reuses_only_payload_bytes(monkeypatch,tmp_path):
    a=tmp_path/'a.npz';b=tmp_path/'b.npz';seed(a);b.write_bytes(a.read_bytes())
    grid=grid0()
    spy=[];real=ocp._encode_source_reference
    def track(*args,**kwargs):
        spy.append(args[0]);return real(*args,**kwargs)
    monkeypatch.setattr(ocp,'_encode_source_reference',track)
    with ocp._portfolio_reference_export_scope():
        x=encode(a,grid,tmp_path/'out-a')
        # A new source archive filename and output require truthful metadata.
        p,q=Path(x['path']),Path(x['source_witness_csv'])
        expected=(p.read_bytes(),q.read_bytes())
        p.write_text('mutated on disk after cache insertion')
        y=encode(b,grid,tmp_path/'out-b')
        assert len(spy)==1
        assert list(y)==list(x)
        assert y['source_trace']==str(b) and y['path']!=x['path']
        assert y['source_witness_csv']!=x['source_witness_csv']
        assert Path(y['path']).read_bytes()==expected[0]
        assert Path(y['source_witness_csv']).read_bytes()==expected[1]
        assert y['sha256']==x['sha256']
        grid.clearance[:,49]=0.
        assert encode(b,grid,tmp_path/'out-c')['sha256']!=x['sha256']
        assert len(spy)==2
        before=spy.copy()
    # The cache is destroyed with its scope; new authorization gets new
    # encoding even for the same unchanged input and raster.
    encode(b,grid,tmp_path/'out-d')
    assert len(spy)==len(before)+1
    assert ocp._REFERENCE_EXPORT_MEMO.get() is None


def test_cache_honors_memory_cap_and_cleans_up_after_error(monkeypatch,tmp_path):
    a=tmp_path/'a.npz';seed(a)
    monkeypatch.setattr(ocp,'_REFERENCE_EXPORT_BYTES',1)
    with pytest.raises(RuntimeError,match='intentional'):
        with ocp._portfolio_reference_export_scope():
            encode(a,grid0(),tmp_path/'out')
            payload,charged,_=ocp._REFERENCE_EXPORT_MEMO.get()
            assert not payload and charged==[0]
            raise RuntimeError('intentional')
    assert ocp._REFERENCE_EXPORT_MEMO.get() is None


def test_numpy_error_policy_and_nonfinite_csv_preserve_old_exception(tmp_path):
    a=tmp_path/'a.npz'
    x=np.zeros((21,51));x[0]=np.arange(51)%2;x[3]=3.
    np.savez_compressed(a,state=x,commands=np.zeros((2,2)),dt_s=.001)
    grid=grid0()
    with ocp._portfolio_reference_export_scope():
        with np.errstate(invalid='ignore'):
            m=encode(a,grid,tmp_path/'warn-ignored')
            assert b',nan,' in Path(m['path']).read_bytes()
        assert not ocp._REFERENCE_EXPORT_MEMO.get()[0]
        with np.errstate(invalid='raise'),pytest.raises(FloatingPointError):
            encode(a,grid,tmp_path/'raises')


def test_capture_rejects_mutated_csv_even_when_length_is_unchanged(monkeypatch,tmp_path):
    a=tmp_path/'a.npz';seed(a);grid=grid0()
    original=ocp._encode_source_reference
    def changed(*args,**kwargs):
        result=original(*args,**kwargs)
        p=Path(result['path'])
        old=p.read_bytes()
        p.write_bytes(b'!'+old[1:])
        return result
    with ocp._portfolio_reference_export_scope():
        with monkeypatch.context() as m:
            m.setattr(ocp,'_encode_source_reference',changed)
            x=encode(a,grid,tmp_path/'tampered')
            assert Path(x['path']).read_bytes().startswith(b'!')
            assert not ocp._REFERENCE_EXPORT_MEMO.get()[0]
        y=encode(a,grid,tmp_path/'genuine')
        assert Path(y['path']).read_bytes().startswith(b'#')
        assert y['sha256']==x['sha256']
        assert ocp._REFERENCE_EXPORT_MEMO.get()[0]


def test_changed_warning_filters_fall_back_to_stock(monkeypatch,tmp_path):
    import warnings
    a=tmp_path/'a.npz';seed(a);grid=grid0();calls=[]
    original=ocp._encode_source_reference
    def spy(*args,**kwargs):
        calls.append(True)
        return original(*args,**kwargs)
    monkeypatch.setattr(ocp,'_encode_source_reference',spy)
    with ocp._portfolio_reference_export_scope():
        encode(a,grid,tmp_path/'first')
        with warnings.catch_warnings():
            warnings.simplefilter('error',RuntimeWarning)
            encode(a,grid,tmp_path/'second')
    assert len(calls)==2
