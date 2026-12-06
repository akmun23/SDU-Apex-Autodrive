"""Bounded deterministic occupancy-raster route proposals.

Geometry only: no Unity/official direction/vehicle or global-optimum claims.
The optimizer must independently replay the selected route's map and gates.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

if __package__:
    from .ros_map_io import MAX_PGM, MAX_YAML, decode_pgm as _decode_pgm, read_ros_yaml
else:
    from ros_map_io import MAX_PGM, MAX_YAML, decode_pgm as _decode_pgm, read_ros_yaml

MAX_ROUTES = 8
MAX_PREVIEW = 96
MAX_SKELETON_NODES = 30_000
MAX_LOOP_NODES = 4096
PRACTICE_PARENT = '0c39e17b3ae88ca70067c76c830c6de542af08c149f0616c06c9de227d79d016'
SCHEMA = 'sdu-map-route-proposals/v1'
FIXED = {'mode':'trinary','negate':0,'occupied_thresh':.65,'free_thresh':.25}
# Populated from the bundled competition occupancy raster, independent of names,
# ROS origin/yaw, PGM header comments, and metadata supplied by the requester.
IROS_RAW_D4 = '60b3b822f7412f47dd407ffbd485923a920098083dc96156b5cbdd30510a2f69'
IROS_FREE_D4 = '0cc5734f57f83b8de613a29fb26b3873cdb67a4f7d57493a903201211627246e'
IROS_FREE_REPEATS = '0911a4dd69f1dd326b3458e71607e20e7d7f7fde4b5b4fd4f0fcdb5579e99724'


def _hash(data: bytes):
    return hashlib.sha256(data).hexdigest()


def _encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def decode_pgm(data):
    pixels, canonical = _decode_pgm(data)
    if min(pixels.shape) < 20:
        raise ValueError('PGM shape or payload is outside limits')
    return pixels, canonical


def parse_ros_yaml(raw, shape):
    cfg = read_ros_yaml(raw, require_mode=True)
    if (any(cfg[k] != v for k, v in FIXED.items())
            or not .005 <= cfg['resolution'] <= .20 or max(shape)*cfg['resolution'] > 160.
            or any(abs(v) > 1000. for v in cfg['origin'])):
        raise ValueError('the map YAML must use mode trinary, negate 0, occupied_thresh 0.65 and free_thresh 0.25, '
                         'a resolution of 0.005 to 0.20 m, an extent of at most 160 m and an origin within 1000 m')
    cfg['image'] = 'map.pgm'
    return cfg


def _mask(pixels):
    # Fixed .25 free threshold and negate=0 matches production ROS MapGrid.
    return pixels>=192


def _si(array, *, trim=False, dedup=False):
    a=np.asarray(array,dtype=np.uint8)
    if trim:
        # Keep the entire support, including disconnected traversable islands.
        # Ignore only non-free framing; a renamed, translated or padded export
        # of the same silhouette is still frozen IROS.
        y,x=np.nonzero(a)
        if len(y)==0:
            raise ValueError('map has no free space')
        a=a[y.min():y.max()+1,x.min():x.max()+1]
    if dedup:
        # Exact integer nearest-neighbor enlargement repeats rows/columns.
        # Removing duplicate neighboring profiles is invariant to that
        # operation and outdoor-only padding. Arbitrary image edits aren't
        # guaranteed to be identifiable by this guard.
        a=a[np.r_[True,np.any(a[1:]!=a[:-1],axis=1)],:]
        a=a[:,np.r_[True,np.any(a[:,1:]!=a[:,:-1],axis=0)]]
    shapes=[]
    for i in range(4):
        b=np.rot90(a,i)
        for c in (b,np.fliplr(b)):
            shapes.append(_hash(f'{c.shape[0]}:{c.shape[1]}:'.encode()+c.tobytes()))
    return min(shapes)


def _reject_held_map(pixels):
    if (_si(pixels)==IROS_RAW_D4 or _si(255-pixels)==IROS_RAW_D4
            or _si(_mask(pixels),trim=True)==IROS_FREE_D4
            or _si(_mask(pixels),trim=True,dedup=True)==IROS_FREE_REPEATS
            or (np.any(pixels<=63) and _si(_mask(255-pixels),trim=True,dedup=True)==IROS_FREE_REPEATS)):
        raise ValueError('IROS/competition track is on hold regardless of file name or frame')


def _metric_xy(cfg, shape, rc):
    r,c=np.asarray(rc).T
    h=shape[0]
    x,y=(c+.5)*cfg['resolution'],(h-r-.5)*cfg['resolution']
    cos,sin=math.cos(cfg['origin'][2]),math.sin(cfg['origin'][2])
    return np.column_stack((cfg['origin'][0]+cos*x-sin*y,cfg['origin'][1]+sin*x+cos*y))


def _metric_rc(cfg, shape, xy):
    x,y=(np.asarray(xy)-np.asarray(cfg['origin'][:2])).T
    cos,sin=math.cos(cfg['origin'][2]),math.sin(cfg['origin'][2])
    k=cfg['resolution']
    return np.column_stack((shape[0]-(cos*y-sin*x)/k-.5,(cos*x+sin*y)/k-.5))


def _hole_anchors(raw):
    connectivity=np.ones((3,3),dtype=bool)
    interior=ndimage.binary_fill_holes(raw,structure=connectivity)&~raw
    labels,count=ndimage.label(interior,structure=connectivity)
    if count>MAX_ROUTES:
        raise ValueError('More than eight occupied interior islands are present; topology is ambiguous.')
    if count==0: return []
    distances=ndimage.distance_transform_edt(interior)
    return ndimage.maximum_position(distances,labels,list(range(1,count+1)))


def _encloses(points, anchor):
    # Standard alternating ray crossings; anchor is in a blocked pixel, never
    # on the buffered centerline graph.
    p,q=points,np.roll(points,-1,axis=0)
    y,x=anchor
    mask=(p[:,0]>y)!=(q[:,0]>y)
    p,q=p[mask],q[mask]
    return np.count_nonzero(x < p[:,1]+(q[:,1]-p[:,1])*(y-p[:,0])/(q[:,0]-p[:,0])) % 2 == 1


def _simple_loops(mask):
    rr,cc=np.where(skeletonize(mask))
    if len(rr)>MAX_SKELETON_NODES:
        raise ValueError('Map has too much branched skeleton geometry for bounded automatic route extraction.')
    order=list(zip(rr.tolist(),cc.tolist()))
    nodes=set(order)
    graph=nx.Graph()
    graph.add_nodes_from(order)
    for r,c in order:
        for dr,dc in ((0,1),(1,-1),(1,0),(1,1)):
            dst=r+dr,c+dc
            if dst not in nodes: continue
            if dr and dc and ((r,c+dc) in nodes or (r+dr,c) in nodes): continue
            graph.add_edge((r,c),dst)
    graph=nx.k_core(graph,k=2)
    loops=[]
    # Distinct biconnected simple cycles can be offered independently. In a
    # chorded block the cycle basis does NOT enumerate user-meaningful choices;
    # explicitly report ambiguity rather than silently choose one.
    for block in nx.biconnected_components(graph):
        if len(block)<3: continue  # bridges only
        g=graph.subgraph(block)
        if any(deg!=2 for _,deg in g.degree):
            raise ValueError('Map has overlapping closed routes with ambiguous topology; no route was selected.')
        if not 12<=len(block)<=MAX_LOOP_NODES:
            raise ValueError('A closed route is too small or large for supported automatic extraction.')
        first=min(block)
        prev,cur=first,min(g.neighbors(first))
        ordered=[first]
        while cur!=first:
            ordered.append(cur)
            nxt=next(k for k in g.neighbors(cur) if k!=prev)
            prev,cur=cur,nxt
        loops.append(np.asarray(ordered))
        if len(loops)>MAX_ROUTES:
            raise ValueError('More than eight closed routes are present; none was selected automatically.')
    return loops


def _gate(mask,res,p,tangent):
    right=np.asarray([tangent[1],-tangent[0]],dtype=float)
    right/=np.linalg.norm(right)
    # Pixel-space raster search along the normal, bounded to 5m either way.
    steps=np.arange(.125,min(5./res,1500)+.125,.125)
    ends=[]
    for sign in (-1,1):
        ray=p+sign*steps[:,None]*right
        q=np.floor(ray+.5).astype(int)
        inside=(q[:,0]>=0)&(q[:,0]<mask.shape[0])&(q[:,1]>=0)&(q[:,1]<mask.shape[1])
        valid=np.zeros(len(q),dtype=bool)
        valid[inside]=mask[q[inside,0],q[inside,1]]
        bad=np.flatnonzero(~valid)
        if not len(bad) or not inside[bad[0]]: return None
        ends.append(ray[bad[0]])
    return np.asarray(ends)


def _oriented_gate(mask,cfg,xy,edge):
    # Pick a nonvertex crossing of local route segment. Averaging over the
    # neighboring tangent direction avoids drawing two gates at pixel corners.
    xy0,xy1=xy[edge],xy[(edge+1)%len(xy)]
    t0,t1=xy[(edge-2)%len(xy)],xy[(edge+3)%len(xy)]
    p=(xy0+xy1)*.5
    tangent=t1-t0
    if np.linalg.norm(tangent)<1.e-6: return None
    center=_metric_rc(cfg,mask.shape,[p,p+tangent])
    r,c=center[1]-center[0]
    # In raster row/column coordinates the metric world transform reflects
    # parity of row with respect to XY; R,C right-normal is (dc,-dr) with
    # R,C vector written row-first. Verify by counted signed crossings below.
    ends=_gate(mask,cfg['resolution'],center[0],np.array([r,c]))
    if ends is None: return None
    a,b=_metric_xy(cfg,mask.shape,ends)
    v=b-a
    cross=v[0]*(xy[:,1]-a[1])-v[1]*(xy[:,0]-a[0])
    if np.any(np.abs(cross)<1.e-8): return None
    pairs=np.flatnonzero(np.sign(cross)!=np.roll(np.sign(cross),-1))
    hits=[]
    for i in pairs:
        j=(i+1)%len(xy)
        p0=xy[i]+(xy[j]-xy[i])*(cross[i]/(cross[i]-cross[j]))
        along=float(np.dot(p0-a,v)/np.dot(v,v))
        if 0.<along<1.:
            hits.append(int(i))
    if hits!=[edge]: return None
    if cross[edge]>0.: a,b=b,a
    return tuple(np.r_[a,b].round(9).tolist())


def _gate_plan(mask,cfg,xy):
    seg=np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)
    stations=np.r_[0.,np.cumsum(seg)]
    total=stations[-1]
    result=[]
    # Require four well-separated directed gates. Search around each target
    # only within a disjoint window; failed geometry cannot be bypassed.
    for target in np.arange(4)*total/4+total/8:
        edges=sorted(range(len(xy)),key=lambda i:(abs(stations[i]-target),i))
        gate=None
        for edge in edges[:96]:
            if abs(stations[edge]-target)>total/12.: break
            gate=_oriented_gate(mask,cfg,xy,edge)
            if gate is not None: break
        if gate is None: return ()
        result.append(gate)
    return tuple(result)


@dataclass(frozen=True)
class Route:
    id: str
    xy_csv: bytes
    length_m: float
    preview: tuple
    gates: tuple

    def public(self):
        return dict(id=self.id,length_m=self.length_m,preview=[list(p) for p in self.preview])


@dataclass(frozen=True)
class InputMap:
    pgm: bytes
    yaml: bytes
    width: int
    height: int
    routes: tuple[Route,...]
    route_error: str | None
    practice_raster: bool

    def public(self):
        return dict(routes=[r.public() for r in self.routes],
                    selected_route_id=self.routes[0].id if len(self.routes)==1 else None,
                    route_error=self.route_error,width=self.width,height=self.height)


def prepare_map(map_pgm, map_yaml):
    pixels,image=decode_pgm(map_pgm)
    _reject_held_map(pixels)
    cfg=parse_ros_yaml(map_yaml,pixels.shape)
    metadata=_encode(cfg)
    practice=(_hash(image)==PRACTICE_PARENT and cfg['resolution']==.05
              and cfg['origin']==[-3.68,-8.49,0.])
    raw=_mask(pixels)
    raw[[0,-1],:]=False
    raw[:,[0,-1]]=False
    distance=ndimage.distance_transform_edt(raw)*cfg['resolution']
    # Center point proposal only. The 50 mm vehicle-footprint gate is
    # checked by the independent reset-free source replay, never relaxed here.
    eroded=distance>=.15+math.sqrt(2)*cfg['resolution']
    routes=[]
    error=None
    try:
        # Compare actual occupied islands in the raw raster with buffered
        # skeleton cycles one-to-one. Clearance must not erase alternatives.
        anchors=_hole_anchors(raw)
        cycles=_simple_loops(eroded)
        correspondence=[[i for i,a in enumerate(anchors) if _encloses(loop,a)] for loop in cycles]
        if any(len(r)!=1 for r in correspondence) or sorted(i for r in correspondence for i in r)!=list(range(len(anchors))):
            raise ValueError('Closed routes change topology under the clearance screen; no route was selected.')
        if not cycles:
            raise ValueError('No closed traversable loop found in the map.')
        for rc in cycles:
            xy=_metric_xy(cfg,pixels.shape,rc)
            area2=float(np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1)))
            if abs(area2)<1.: raise ValueError('A possible loop is too small to identify a driveable route.')
            if area2>0: xy=np.vstack((xy[:1],xy[1:][::-1]))
            length=float(np.sum(np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)))
            if not 4.<=length<=220.: raise ValueError('A possible loop is outside supported physical path lengths.')
            csv=''.join('%.9f,%.9f\n'%tuple(p) for p in xy).encode()
            gates=_gate_plan(raw,cfg,xy)
            if not gates:
                raise ValueError('A closed route lacks four unambiguous physical crossing gates.')
            inds=np.linspace(0,len(xy),min(MAX_PREVIEW,len(xy)),endpoint=False,dtype=int)
            preview=tuple(tuple(r) for r in xy[inds].round(5).tolist())
            identifier=_hash(_encode(dict(schema=SCHEMA,map_sha256=_hash(image),
                                         metadata_sha256=_hash(metadata),route_sha256=_hash(csv),gates=gates)))
            routes.append(Route(identifier,csv,length,preview,gates))
        routes.sort(key=lambda r:r.id)
    except ValueError as exc:
        # Return reason to the UI without giving a partial false-choice/default.
        error=str(exc)
        routes.clear()
    h,w=pixels.shape
    return InputMap(image,metadata,w,h,tuple(routes),error,practice)
