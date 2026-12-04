"""Map-intake only. No optimizer, native build, competition map or external runtime."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import threading
import time

import numpy as np
import pytest

import optimizer_input_campaign as app
import optimizer_input_catalog as catalog
import optimizer_map_routes as routes


def ring(size=128):
    r, c = np.indices((size, size), dtype=np.int32)
    d = np.hypot((r-size//2)*.04, (c-size//2)*.04)
    inner, outer = (12.5, 16.2) if size == 1024 else (1.1, 2.1)
    pgm = f'P5\n{size} {size}\n255\n'.encode() + np.where(
        (d > inner) & (d < outer), 254, 0).astype(np.uint8).tobytes()
    yaml = json.dumps(dict(image='large-loop.pgm', mode='trinary', resolution=.04,
                           origin=[-size*.02, -size*.02, 0.], negate=0,
                           free_thresh=.25, occupied_thresh=.65)).encode()
    return pgm, yaml


@pytest.fixture
def observed(monkeypatch):
    calls = []
    original = routes.prepare_map
    def counted(*args):
        calls.append(tuple(type(v) for v in args))
        return original(*args)
    monkeypatch.setattr(routes, 'prepare_map', counted)
    return calls


def make(c, pair, route=None, *, revision=None, direction='clockwise', seed=None):
    return c.create(*pair, seed, route_id=route, direction=direction, expected_revision=revision)


def evidence(c):
    obj = app.InputCampaignManager(c.workspace.parent.parent)
    m = obj._verify(obj._load(), full=True)
    assert m['code'] == app._files_digest()
    assert obj._load()['manifest'] == app._sha((obj.bundle/'manifest.json').read_bytes())
    for name in m['files']:
        assert (obj.bundle/name).stat().st_mode & 0o777 == 0o400
    assert (obj.bundle/'manifest.json').stat().st_mode & 0o777 == 0o400
    assert m['work'] == app._identity(obj.work) and m['engine'] == app._identity(obj.engine)
    assert not list(obj.work.iterdir())
    return ({k:v for k,v in m.items() if k not in ('work','engine','id')},
            {name:(obj.bundle/name).read_bytes() for name in m['files']})


@pytest.mark.parametrize('direction, seeded', [('clockwise', False), ('counterclockwise', True)])
def test_large_identical_upload_one_prepare_preserves_all_evidence(tmp_path, observed, direction, seeded):
    data = ring(1024)
    reference = routes.prepare_map(*data)
    assert reference.routes[0].id == 'b1feeee72f5eb22f44acdc1760cf0a996a6e1f8606c741f157607f53c26dce90'
    first = catalog.InputCampaignCatalog(tmp_path/'with')
    oracle = catalog.InputCampaignCatalog(tmp_path/'without')
    view = first.preview_for_create(*data)
    assert view == reference.public() and not list(first.root.iterdir())
    selected = view['selected_route_id']
    view['routes'][0]['preview'][0][0] = 9999  # detached public values, never trusted again
    seed = None
    if seeded:
        buf=io.BytesIO()
        np.savez(buf, schema=app._SEED_SCHEMA, dt_s=.025, state=np.zeros((21,31)),
                 controls=np.stack([np.zeros(30),np.ones(30)*.4]), iteration=18)
        seed=buf.getvalue()
    # Distinct objects with the same exact bytes, as independent uploads.
    cloned = tuple(bytes(bytearray(v)) for v in data)
    assert all(v is not x for v,x in zip(data,cloned))
    a = make(first,cloned,selected,direction=direction,seed=seed)
    assert len(observed)==2
    b = make(oracle,cloned,selected,direction=direction,seed=seed)
    assert len(observed)==3
    assert a['phase']==b['phase']=='ready' and a['actions']==b['actions']==['start']
    assert a['id']!=b['id'] and a['best_lap_s'] is b['best_lap_s'] is None
    assert evidence(first)==evidence(oracle)
    m, files = evidence(first)
    assert files['original.pgm']==data[0] and files['original.yaml']==data[1]
    assert files['map.yaml']==reference.yaml and files['map.pgm']==reference.pgm
    assert files['selected_route.csv']==reference.routes[0].xy_csv
    gates=reference.routes[0].gates
    if direction=='counterclockwise':
        gates = [(*g[2:],*g[:2]) for g in reversed(gates)]
    assert m['routes']==reference.public()['routes'] and m['route_gates']==[list(g) for g in gates]


@pytest.fixture
def small(tmp_path,monkeypatch):
    # Exercise all synchronization/failure paths cheaply, in addition to the real cut-off above.
    monkeypatch.setattr(catalog, '_MIN_PREVIEW_BYTES', 1)
    return catalog.InputCampaignCatalog(tmp_path/'lib'), ring()


@pytest.mark.parametrize('change', ['comment','yaml','restart','expiry','code','context'])
def test_exact_bytes_and_context_required(small, observed, monkeypatch, change):
    c,data=small
    if change=='expiry':
        monkeypatch.setattr(catalog,'_PREVIEW_SECONDS',-1.)
    rid=c.preview_for_create(*data)['selected_route_id']
    if change=='comment':
        data=(data[0].replace(b'P5\n',b'P5\n# same pixels\n',1),data[1])
    elif change=='yaml':
        data=(data[0],data[1]+b'\n')
    elif change=='restart':
        c=catalog.InputCampaignCatalog(c.root)
    elif change=='code':
        monkeypatch.setattr(app,'_files_digest',lambda:'f'*64)
    elif change=='context':
        other=catalog.InputCampaignCatalog(c.root)
        prior=make(other,data,rid)
        assert len(observed)==2
        make(c,data,rid,revision=prior['id'])
        assert len(observed)==3
        return
    make(c,data,rid)
    assert len(observed)==2


@pytest.mark.parametrize('invalid',['missing','open','mutable','size'])
def test_failed_preview_or_nonqualifying_input_invalidates(small, observed, invalid):
    c,data=small
    rid=c.preview_for_create(*data)['selected_route_id']
    if invalid=='open':
        cut=bytearray(data[0]); n=len(cut)-128**2
        for row in range(128):
            cut[n+row*128+60:n+row*128+68]=bytes(8)
        assert not c.preview_for_create(bytes(cut),data[1])['routes']
    else:
        invalid_pgm={'missing':b'', 'mutable':bytearray(data[0]), 'size':bytes(app.MAX_PGM+1)}[invalid]
        with pytest.raises(ValueError):
            c.preview_for_create(invalid_pgm,data[1])
    make(c,data,rid)
    assert len(observed)==3


@pytest.mark.parametrize('invalid',['route','seed','upload-type'])
def test_hits_do_not_authorize_route_seed_or_mutable_input(small, observed, invalid):
    c,data=small
    rid=c.preview_for_create(*data)['selected_route_id']
    args=(bytearray(data[0]),data[1]) if invalid=='upload-type' else data
    with pytest.raises(ValueError):
        make(c,args,'f'*64 if invalid=='route' else rid,seed=b'not an NPZ' if invalid=='seed' else None)
    assert c.status()['phase']=='empty' and not list(c.root.glob('run-*'))
    make(c,data,rid)
    assert len(observed)==(3 if invalid=='upload-type' else 2)


def test_failed_selection_does_not_authorize_wrong_direction(small,observed):
    c,data=small
    rid=c.preview_for_create(*data)['selected_route_id']
    with pytest.raises(ValueError):
        make(c,data,rid,direction='wrong')
    assert c.status()['phase']=='empty'
    assert len(observed)==1


def test_static_preview_remains_stateless(tmp_path, observed, monkeypatch):
    monkeypatch.setattr(catalog, '_MIN_PREVIEW_BYTES', 1)
    c = catalog.InputCampaignCatalog(tmp_path/'lib')
    data = ring()
    view = catalog.InputCampaignCatalog.preview(*data)
    assert c.preview(*data) == view and not list(c.root.iterdir())
    with pytest.raises(ValueError):
        catalog.InputCampaignCatalog.preview(b'', data[1])
    make(c, data, view['selected_route_id'])
    assert len(observed) == 4  # two stateless previews, invalid attempt, and full create


def test_small_default_uncached(tmp_path,observed):
    c=catalog.InputCampaignCatalog(tmp_path/'lib')
    data=ring()
    assert len(data[0])<catalog._MIN_PREVIEW_BYTES
    rid=c.preview_for_create(*data)['selected_route_id']
    make(c,data,rid)
    assert len(observed)==2


def test_overlapping_old_preview_cannot_revive_after_failed_new_preview(small,monkeypatch):
    c,data=small
    original=routes.prepare_map
    live, release=threading.Event(),threading.Event()
    calls=[]
    def slow(*args):
        calls.append(1)
        if len(calls)==1:
            live.set()
            assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(routes,'prepare_map',slow)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(c.preview_for_create,*data)
        assert live.wait(5)
        try:
            with pytest.raises(ValueError):
                c.preview_for_create(b'',data[1])
        finally:
            release.set()
        rid=future.result(timeout=5)['selected_route_id']
    make(c,data,rid)
    assert len(calls)==3


def test_parallel_creates_consume_at_most_once(small, observed):
    c,data=small
    rid=c.preview_for_create(*data)['selected_route_id']
    gate=threading.Barrier(2)
    def create(_):
        gate.wait(5)
        try:
            return make(c,data,rid)['id']
        except RuntimeError as err:
            assert 'revision changed' in str(err)
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(create,range(2)))
    winner,=[x for x in results if x is not None]
    assert len(observed)==1
    make(c,data,rid,revision=winner)
    assert len(observed)==2


def test_reclaim_expired_memory_without_another_request(small,monkeypatch):
    c,data=small
    monkeypatch.setattr(catalog,'_PREVIEW_SECONDS',0.02)
    assert c.preview_for_create(*data)['selected_route_id']
    deadline=time.monotonic()+2.
    while c._preview_entry is not None and time.monotonic()<deadline:
        time.sleep(.005)
    assert c._preview_entry is None and c._preview_timer is None
