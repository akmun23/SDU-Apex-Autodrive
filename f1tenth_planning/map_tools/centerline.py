"""Closed free-space centerline of a ROS occupancy map and its rear-axle footprint clearance.

Seeds the geometric initial raceline of generate_geometric_raceline.py. No surrogate
physical friction/vehicle parameters are used here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from scipy.interpolate import CubicSpline, splev, splprep
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from raceline_optimizer.track.authority import BODY_LIMITS, MapGrid

# Precomputed once; do not allocate sampling grids in the control loop.
_EDGE_ALONG = BODY_LIMITS[:2]
_EDGE_SIDE = BODY_LIMITS[2:]
_FOOTPRINT_LOCAL = np.asarray(
    [(a,b) for a in _EDGE_ALONG for b in np.linspace(*_EDGE_SIDE,7)] +
    [(a,b) for b in _EDGE_SIDE for a in np.linspace(*_EDGE_ALONG,15)],
    dtype=float)
_FOOTPRINT_UNSAMPLED_CORRECTION = .5*max(
    (_EDGE_ALONG[1]-_EDGE_ALONG[0])/14,
    (_EDGE_SIDE[1]-_EDGE_SIDE[0])/6)
DEFAULT_WALL_MARGIN_M = 0.05


def load_grid(pgm: Path, cfg: dict) -> MapGrid:
    image = cv2.imread(str(pgm), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2:
        raise ValueError(f'Invalid grayscale map image: {pgm}')
    if image.dtype != np.uint8:
        image = (image / np.iinfo(image.dtype).max * 255).astype(np.uint8)
    return MapGrid.from_pixels(image, cfg)


def footprint_clearances(grid: MapGrid, poses: np.ndarray) -> np.ndarray:
    """Conservative rear-axle footprint clearance for (x, y, yaw) poses."""
    along, side = _FOOTPRINT_LOCAL.T
    result = np.empty(len(poses), dtype=float)
    # Bound probe memory without interpolating across poses. Use scalar trig to
    # preserve the same coordinates and rounding as the original pose check.
    for start in range(0, len(poses), 256):
        block = poses[start:start + 256]
        x, y = block[:, :2].T[:, :, None]
        c = np.array([math.cos(yaw) for yaw in block[:, 2]])[:, None]
        s = np.array([math.sin(yaw) for yaw in block[:, 2]])[:, None]
        world = np.stack((x + c*along - s*side, y + s*along + c*side), axis=-1)
        result[start:start + len(block)] = (grid.distance(world).min(axis=1)
                                           - _FOOTPRINT_UNSAMPLED_CORRECTION
                                           - DEFAULT_WALL_MARGIN_M)
    return result


def skeleton_cycle(free):
    mask = skeletonize(free)
    rr, cc = np.where(mask)
    nodes = {(int(r), int(c)) for r,c in zip(rr,cc)}
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for r,c in nodes:
        for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
            p=(r+dr,c+dc)
            if p in nodes:
                # Prevent diagonal shortcuts across an already-connected pixel corner.
                if dr and dc and ((r,c+dc) in nodes or (r+dr,c) in nodes):
                    continue
                graph.add_edge((r,c),p)
    # Peel the same 2-core without rescanning every surviving node per layer.
    leaves = [node for node, degree in graph.degree if degree <= 1]
    while leaves:
        node = leaves.pop()
        # A queued leaf can become isolated, but never gains neighbors.
        neighbor = next(iter(graph[node]), None)
        graph.remove_node(node)
        if neighbor is not None and graph.degree[neighbor] == 1:
            leaves.append(neighbor)
    if len(graph)<12:
        raise ValueError('No closed free-space centerline found.')
    # For a normal racetrack the 2-core is a single loop. If noisy branch cycles
    # exist, use the longest cycle in the cycle basis of the biggest component.
    components=sorted(nx.connected_components(graph),key=len,reverse=True)
    best=[]
    for comp in components[:3]:
        sub=graph.subgraph(comp)
        cycles=nx.cycle_basis(sub)
        for cyc in cycles:
            if len(cyc)>len(best):
                best=cyc
    if len(best)<12:
        raise ValueError('Ambiguous skeleton: no usable closed cycle.')
    return np.array([(c,r) for r,c in best], dtype=float)


@dataclass
class Track:
    xy: np.ndarray
    s: np.ndarray
    length: float
    heading: np.ndarray
    kappa: np.ndarray
    tree: cKDTree

    @classmethod
    def from_xy(cls, xy: np.ndarray, spacing, smoothing=0.02):
        xy=np.asarray(xy,dtype=float)
        if len(xy)>2 and np.linalg.norm(xy[0]-xy[-1]) < 1e-6:
            xy=xy[:-1]
        if len(xy)<12:
            raise ValueError('Need at least 12 centerline points')
        step=np.linalg.norm(np.diff(np.vstack([xy,xy[:1]]),axis=0),axis=1)
        keep=step>1e-5
        xy=xy[keep]
        p=np.concatenate([[0.],np.cumsum(np.linalg.norm(np.diff(np.vstack([xy,xy[:1]]),axis=0),axis=1))])
        L=float(p[-1]); n=max(80,int(math.ceil(L/spacing)))
        # Periodic cubic spline in arclength; modest smoothing of pixel-grid artifacts.
        try:
            # FITPACK treats its last sample as the periodic endpoint.
            closed = np.vstack([xy, xy[0]])
            tck,_=splprep(closed.T,u=p/L,per=True,s=(smoothing**2)*len(xy),k=3)
            dense=np.stack(splev(np.linspace(0,1,4*n,endpoint=False),tck),axis=-1)
        except (ValueError,TypeError):
            dense=xy
        cum=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(np.vstack([dense,dense[:1]]),axis=0),axis=1))]
        LL=cum[-1]
        a=np.linspace(0.,LL,n,endpoint=False)
        # Interpolate periodic dense curve without edge artifacts.
        x=np.interp(a,cum,np.r_[dense[:,0],dense[0,0]])
        y=np.interp(a,cum,np.r_[dense[:,1],dense[0,1]])
        sampled=np.column_stack([x,y])
        actual=np.linalg.norm(np.diff(np.vstack([sampled,sampled[:1]]),axis=0),axis=1)
        s=np.r_[0.,np.cumsum(actual[:-1])]
        L=float(np.sum(actual))
        # Exact periodic cubic on uniform chord-length parametrization.
        csx=CubicSpline(np.r_[s,L],np.r_[x,x[0]],bc_type='periodic')
        csy=CubicSpline(np.r_[s,L],np.r_[y,y[0]],bc_type='periodic')
        ddx,ddy=csx(s,1),csy(s,1)
        heading=np.arctan2(ddy,ddx)
        kappa=(ddx*csy(s,2)-ddy*csx(s,2))/np.maximum((ddx*ddx+ddy*ddy)**1.5,1.e-12)
        return cls(sampled,s,L,heading,kappa,cKDTree(sampled))

    def reversed(self):
        # Keep the seam and geometry fixed; only change the travel direction.
        indices = np.r_[0, np.arange(len(self.s)-1, 0, -1)]
        xy = self.xy[indices]
        s = np.r_[0., self.length - self.s[indices[1:]]]
        h = self.heading[indices]
        heading = np.arctan2(-np.sin(h), -np.cos(h))
        return Track(xy, s, self.length, heading, -self.kappa[indices], cKDTree(xy))

    def at(self, s):
        q=float(s)%self.length
        x=np.interp(q,np.r_[self.s,self.length],np.r_[self.xy[:,0],self.xy[0,0]])
        y=np.interp(q,np.r_[self.s,self.length],np.r_[self.xy[:,1],self.xy[0,1]])
        j=max(0,min(len(self.s)-1,int(np.searchsorted(self.s,q,side='right')-1)))
        k=(j+1)%len(self.s)
        s0=float(self.s[j]);s1=float(self.s[k]) if k>j else self.length
        alpha=float(np.clip((q-s0)/max(s1-s0,1e-9),0.,1.))
        a=float(self.heading[j]+alpha*math.atan2(math.sin(self.heading[k]-self.heading[j]),math.cos(self.heading[k]-self.heading[j])))
        return x,y,a

    def project(self, x,y, previous_s):
        _,inds=self.tree.query([x,y],k=12)
        best=None
        for i in inds:
            for ix in (int(i)-1,int(i)):
                j=ix%len(self.xy); k=(j+1)%len(self.xy)
                a,b=self.xy[j],self.xy[k]
                d=b-a; dd=float(d@d)
                if dd<1e-10: continue
                t=np.clip(np.dot([x-a[0],y-a[1]],d)/dd,0,1)
                p=a+t*d
                se=float(self.s[j]+t*np.linalg.norm(d))
                if previous_s is not None:
                    se+=self.length*round((previous_s-se)/self.length)
                    if abs(se-previous_s)>max(2.0,.12*self.length):
                        continue
                dist=float((x-p[0])**2+(y-p[1])**2)
                if best is None or dist<best[0]:
                    best=(dist,se)
        return None if best is None else best[1]


def validated_track(grid: MapGrid, xy: np.ndarray, spacing: float,
                            source: str, *, smoothing: float = 0.02) -> Track:
    """Never relax map clearance to make a seed fit.

    Sample between optimizer nodes as well: a node-only clearance check can
    miss interpolated path segments leaving the free corridor.
    """
    track = Track.from_xy(xy, spacing=spacing, smoothing=smoothing)
    step = np.linalg.norm(np.roll(track.xy, -1, axis=0) - track.xy, axis=1)
    fractions = np.linspace(0., 1., 5, endpoint=False)
    probe = (track.xy[:, None, :] + fractions[None, :, None] *
             (np.roll(track.xy, -1, axis=0) - track.xy)[:, None, :])
    values = np.asarray(grid.distance(probe.reshape(-1, 2)))
    minimum = float(np.min(values))
    if not np.isfinite(minimum) or minimum < .15:
        raise ValueError(
            f'{source}: candidate centerline crosses occupied/unknown or '
            f'out-of-bounds cells (minimum interpolated clearance '
            f'{minimum:.3f} m, required 0.150 m).')
    if not np.isfinite(track.length) or track.length <= 0. or not np.all(np.isfinite(step)):
        raise ValueError(f'{source}: nonfinite centerline geometry')
    return track


def map_to_track(grid: MapGrid, spacing: float):
    """Extract and validate the free-space skeleton, with and without smoothing."""
    errors = []
    try:
        rc = skeleton_cycle(grid.free)
        xy = grid.pixel_to_world(rc[:, 0], rc[:, 1])
        # Prefer the mild smoothing, but attempt no smoothing if the spline
        # overshoots the free region. Both paths use identical map checks.
        try:
            return validated_track(grid, xy, spacing, 'map skeleton')
        except ValueError as exc:
            errors.append(str(exc))
            # No smoothing of pixel-loop vertices avoids B-spline overshoot.
            try:
                return validated_track(
                    grid, xy, spacing, 'map skeleton without smoothing',
                    smoothing=0.0)
            except ValueError as unsmoothed_error:
                errors.append(str(unsmoothed_error))
    except (ValueError, nx.NetworkXException) as exc:
        errors.append(str(exc))

    raise ValueError(
        'No safe closed centerline extracted from PGM. '
        'This usually means the skeleton selected a wrong/spurious loop, '
        'not that the vehicle itself cannot clear the track. '
        'Checked candidates: ' + ' | '.join(errors))
