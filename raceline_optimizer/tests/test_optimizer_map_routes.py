"""Geometry-only tests; no IPOPT, C++ compile or external runtime."""
import io
import json
from pathlib import Path

import numpy as np
import pytest

import optimizer_map_routes as routes
from optimizer_input_campaign import InputCampaignManager
from optimizer_route_contract import load_map_route, ordered_crossings

REPO=Path(__file__).resolve().parents[2]


def test_qualified_preview_real_practice_with_four_forward_gates(tmp_path):
    p=REPO/'f1tenth_planning/maps'
    args=((p/'practice.pgm').read_bytes(),(p/'practice.yaml').read_bytes())
    original=routes.prepare_map(*args)
    assert original.route_error is None and original.practice_raster
    assert len(original.routes)==1
    r=original.routes[0]
    assert 20.<r.length_m<45. and len(r.gates)==4
    assert r==routes.prepare_map(*args).routes[0]
    assert original.public()['selected_route_id']==r.id
    m=InputCampaignManager(tmp_path/'cw')
    state=m.create(*args,direction='clockwise')
    assert state['practice_reference'] and state['actions']==['start']
    assert (m.bundle/'original.pgm').read_bytes()==args[0]
    cfg,digest=m._route_contract(m._verify(m._load()))
    engine=load_map_route(m.bundle/'selected_route.csv',cfg['csv_sha256'],
                          cfg['direction'],cfg['gates'])
    assert engine.sha256==digest and engine.contract==cfg
    assert len(ordered_crossings(np.vstack([engine.xy,engine.xy[:1]]),engine.gates))==4
    cc=InputCampaignManager(tmp_path/'ccw')
    state=cc.create(*args,direction='counterclockwise')
    assert not state['practice_reference'] and state['actions']==['start']
    cfg,digest=cc._route_contract(cc._verify(cc._load()))
    engine=load_map_route(cc.bundle/'selected_route.csv',cfg['csv_sha256'],
                          cfg['direction'],cfg['gates'])
    assert engine.sha256==digest and engine.winding==1
    assert len(ordered_crossings(np.vstack([engine.xy,engine.xy[:1]]),engine.gates))==4


def _pgm(a, header=''):
    h,w=a.shape
    return f'P5\n{header}{w} {h}\n255\n'.encode()+a.astype(np.uint8).tobytes()


def _yaml(*,heading=0.,scale=.05,name='independent-circuit.pgm',x=-3.2):
    return json.dumps(dict(image=name,mode='trinary',resolution=scale,origin=[x,-3.2,heading],
                           negate=0,free_thresh=.25,occupied_thresh=.65)).encode()


def _ring(width=128, centers=((64,64),)):
    rows,cols=np.indices((128,width))
    free=np.zeros((128,width),bool)
    for cx,cy in centers:
        d=np.hypot((rows-cy)*.05,(cols-cx)*.05)
        free|=(d>1.3)&(d<2.6)
    return np.where(free,254,0).astype(np.uint8)


def test_generic_immutable_selection_no_prior_whitelist_and_exact_units(tmp_path):
    map_a=_ring()
    data=_pgm(map_a)
    meta=_yaml()
    preview=InputCampaignManager.preview(data,meta)
    assert preview['route_error'] is None and len(preview['routes'])==1
    selected=preview['selected_route_id']
    assert selected and len(preview['routes'][0]['preview'])<=96
    assert InputCampaignManager.preview(_pgm(map_a,'# arbitrary header\n'),_yaml(name='renamed.pgm'))==preview
    frame=InputCampaignManager.preview(data,_yaml(x=-3.01,heading=.3))
    assert frame['selected_route_id']!=selected
    instance=InputCampaignManager(tmp_path/'new')
    with pytest.raises(ValueError): instance.create(data,_yaml(heading=.3),route_id=selected,direction='clockwise')
    assert not instance.job.exists()
    ready=instance.create(data,meta,route_id=selected,direction='clockwise')
    assert ready['actions']==['start'] and not ready['practice_reference']
    assert ready['direction']=='clockwise' and ready['selected_route_id']==selected
    assert not (instance.bundle/'seed.npz').exists() and not list(instance.workspace.iterdir())
    map_a[0,0]=205
    other=InputCampaignManager.preview(_pgm(map_a),meta)
    assert other['selected_route_id']!=selected  # even occupied-color-only edit binds a new input


def test_multiple_routes_no_automatic_choice_and_direction_explicit(tmp_path):
    data=_pgm(_ring(255,((64,64),(190,64))))
    meta=_yaml()
    p=InputCampaignManager.preview(data,meta)
    assert p['route_error'] is None
    ids=[r['id'] for r in p['routes']]
    assert ids==sorted(set(ids)) and len(ids)==2
    assert p['selected_route_id'] is None
    m=InputCampaignManager(tmp_path/'choose')
    with pytest.raises(ValueError,match='Choose one'):
        m.create(data,meta,direction='clockwise')
    hold=m.create(data,meta,route_id=ids[1])
    assert hold['actions']==[] and hold['direction'] is None
    with pytest.raises(RuntimeError): m.action('start')
    new=InputCampaignManager(tmp_path/'chosen')
    r=new.create(data,meta,route_id=ids[1],direction='counterclockwise')
    assert r['actions']==['start'] and r['selected_route_id']==ids[1]


def test_open_and_ambiguous_chorded_geometry_has_no_default(tmp_path):
    a=_ring()
    a[:,63:69]=0
    open_preview=InputCampaignManager.preview(_pgm(a),_yaml())
    assert open_preview['routes']==[] and open_preview['selected_route_id'] is None
    assert open_preview['route_error']
    m=InputCampaignManager(tmp_path/'open')
    with pytest.raises(ValueError): m.create(_pgm(a),_yaml(),direction='clockwise')
    a=_ring()
    a[61:68,16:111]=254  # split interior via an across-center drivable chord
    ambiguous=InputCampaignManager.preview(_pgm(a),_yaml())
    assert ambiguous['routes']==[] and ambiguous['route_error']


def test_held_activated_by_geometry_not_name_resolution_or_integer_nearest_repeat():
    data=(REPO/'f1tenth_planning/maps/competition.pgm').read_bytes()
    a,_=routes.decode_pgm(data)
    for raster in [a,np.rot90(a,1),255-a,np.where(a>=192,255,0),
                   np.pad(np.rot90(a,2),((4,2),(1,3))),
                   np.repeat(np.repeat(np.rot90(a),2,axis=0),2,axis=1)]:
        with pytest.raises(ValueError,match='IROS/competition track is on hold'):
            routes.prepare_map(_pgm(raster,'# changed basename and raster header\n'),_yaml(scale=.025))


def test_metadata_hygiene_and_bounds():
    a=_ring()
    p=_pgm(a)
    for raw in [_yaml(name='../../unsafe-map.pgm'),_yaml(scale=.00001),
                _yaml(heading=float('nan')),b'image: &x [*x]',b'\0'*4097,
                _yaml()+b'\n---\n{}']:
        with pytest.raises(ValueError): routes.prepare_map(p,raw)
    for bad in (p[:-1],p+b'\0',b'P5\n5000 2000\n255\n\0'):
        with pytest.raises(ValueError): routes.prepare_map(bad,_yaml())
