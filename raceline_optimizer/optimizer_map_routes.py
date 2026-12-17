"""Bounded deterministic occupancy-raster route proposals.

Geometry only: no Unity/official direction/vehicle or global-optimum claims.
The optimizer must independently replay the selected route's map and gates.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from map_track import MapGrid
from optimizer_route_contract import MapRoute
from ros_map_io import decode_pgm, read_ros_yaml

MAX_ROUTES = 8
MAX_SKELETON_NODES = 30_000
MAX_LOOP_NODES = 4096
SCHEMA = 'sdu-map-route-proposals/v1'
FIXED = {'mode':'trinary','negate':0,'occupied_thresh':.65}
# A free threshold at or below 0.196 keeps unknown cells (pixel 205) out of free space; 0.25 admits them.
FREE_THRESH = (.05,.25)


def _hash(data: bytes):
    return hashlib.sha256(data).hexdigest()


def _encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def parse_ros_yaml(raw, shape):
    cfg = read_ros_yaml(raw, require_mode=True)
    if (any(cfg[k] != v for k, v in FIXED.items())
            or not FREE_THRESH[0] <= cfg['free_thresh'] <= FREE_THRESH[1]
            or not .005 <= cfg['resolution'] <= .20 or max(shape)*cfg['resolution'] > 160.
            or any(abs(v) > 1000. for v in cfg['origin'])):
        raise ValueError('the map YAML must use mode trinary, negate 0, occupied_thresh 0.65, a free_thresh from 0.05 to 0.25, '
                         'a resolution of 0.005 to 0.20 m, an extent of at most 160 m and an origin within 1000 m')
    cfg['image'] = 'map.pgm'
    return cfg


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


def _oriented_gate(grid,xy,edge):
    # Pick a nonvertex crossing of local route segment. Averaging over the
    # neighboring tangent direction avoids drawing two gates at pixel corners.
    xy0,xy1=xy[edge],xy[(edge+1)%len(xy)]
    t0,t1=xy[(edge-2)%len(xy)],xy[(edge+3)%len(xy)]
    p=(xy0+xy1)*.5
    tangent=t1-t0
    if np.linalg.norm(tangent)<1.e-6: return None
    center=grid.world_to_pixel([p,p+tangent])
    r,c=center[1]-center[0]
    # In raster row/column coordinates the metric world transform reflects
    # parity of row with respect to XY; R,C right-normal is (dc,-dr) with
    # R,C vector written row-first. Verify by counted signed crossings below.
    ends=_gate(grid.free,grid.resolution,center[0],np.array([r,c]))
    if ends is None: return None
    a,b=grid.pixel_to_world(ends[:,1],ends[:,0])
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


def _gate_plan(grid,xy):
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
            gate=_oriented_gate(grid,xy,edge)
            if gate is not None: break
        if gate is None: return ()
        result.append(gate)
    return tuple(result)


@dataclass(frozen=True)
class MapAuthority:
    grid: MapGrid
    route: MapRoute
    map_digest: str


def prepare_authority(image, metadata, *, direction, selected_route_id=None):
    """Derive the grid and the selected route from the same immutable map bytes."""
    if direction not in ('clockwise','counterclockwise'):
        raise ValueError('unsupported signed direction')
    winding=-1 if direction=='clockwise' else 1
    pixels, image = decode_pgm(Path(image).read_bytes())
    if min(pixels.shape) < 20:
        raise ValueError('PGM shape or payload is outside limits')
    cfg = parse_ros_yaml(Path(metadata).read_bytes(), pixels.shape)
    metadata = _encode(cfg)
    map_digest=_hash(image + b'\0' + metadata)
    if winding==1 and map_digest!='74e0df00e96f7b0331b3afc769abd2b189d0f1784b3a7753d2c84ea1a8248faf':
        raise ValueError('counterclockwise is supported only for the canonical Competition map')
    grid = MapGrid.from_pixels(pixels, cfg)
    eroded = grid.clearance >= .15 + math.sqrt(2)*grid.resolution
    routes = []
    # Compare actual occupied islands in the raw raster with buffered
    # skeleton cycles one-to-one. Clearance must not erase alternatives.
    anchors=_hole_anchors(grid.free)
    cycles=_simple_loops(eroded)
    correspondence=[[i for i,a in enumerate(anchors) if _encloses(loop,a)] for loop in cycles]
    if any(len(r)!=1 for r in correspondence) or sorted(i for r in correspondence for i in r)!=list(range(len(anchors))):
        raise ValueError('Closed routes change topology under the clearance screen; no route was selected.')
    if not cycles:
        raise ValueError('No closed traversable loop found in the map.')
    for rc in cycles:
        xy=grid.pixel_to_world(rc[:,1],rc[:,0])
        area2=float(np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1)))
        if abs(area2)<1.: raise ValueError('A possible loop is too small to identify a driveable route.')
        if area2*winding<0: xy=np.vstack((xy[:1],xy[1:][::-1]))
        length=float(np.sum(np.linalg.norm(np.roll(xy,-1,axis=0)-xy,axis=1)))
        if not 4.<=length<=220.: raise ValueError('A possible loop is outside supported physical path lengths.')
        csv=''.join('%.9f,%.9f\n'%tuple(p) for p in xy).encode()
        gates=_gate_plan(grid,xy)
        if not gates:
            raise ValueError('A closed route lacks four unambiguous physical crossing gates.')
        if selected_route_id is not None:
            identifier = _hash(_encode(dict(schema=SCHEMA, map_sha256=_hash(image),
                                            metadata_sha256=_hash(metadata), route_sha256=_hash(csv), gates=gates)))
            if identifier != selected_route_id:
                continue
        routes.append((csv, gates))

    if len(routes) != 1:
        raise ValueError('an unambiguous selected route is required')
    csv, gates = routes[0]
    xy = np.loadtxt(io.BytesIO(csv), delimiter=',', ndmin=2)
    for field in (xy, grid.image, grid.free, grid.origin, grid.clearance):
        field.setflags(write=False)
    route = MapRoute(xy, _hash(csv), gates, winding)
    return MapAuthority(grid, route, map_digest)
