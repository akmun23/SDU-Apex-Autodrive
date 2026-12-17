"""Bounded input validation for ROS trinary map assets."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import yaml

MAX_PIXELS = 1 << 20
MAX_PGM = MAX_PIXELS + 1024
MAX_YAML = 4096
NAME = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9_. -]{0,116}\.pgm', re.I)


def _same_numeric(v):
    return type(v) in (int,float) and abs(v)<=1.e12 and math.isfinite(v)


def _small(data, cap):
    if type(data) is not bytes or not 0<len(data)<=cap:
        raise ValueError('missing or oversized input')
    return data


def decode_pgm(data: bytes) -> tuple[np.ndarray, bytes]:
    _small(data,MAX_PGM)
    if not data.startswith(b'P5'):
        raise ValueError('binary P5 map required')
    h=data[:1024]
    i=0
    tokens=[]
    for _ in range(4):
        while i<len(h):
            if h[i] in b' \t\r\n':
                i+=1
            elif h[i]==35:
                end=h.find(b'\n',i+1)
                if end<0: raise ValueError('PGM comment exceeds header limit')
                i=end+1
            else:
                break
        start=i
        while i<len(h) and h[i] not in b' \t\r\n#': i+=1
        tokens.append(h[start:i])
    if (tokens[0]!=b'P5' or tokens[-1]!=b'255' or not all(
            re.fullmatch(rb'[1-9][0-9]{0,3}',p) for p in tokens[1:3])
            or i==len(h) or h[i] not in b' \t\r\n'):
        raise ValueError('only eight-bit binary PGM supported')
    w, ht=map(int,tokens[1:3])
    # Permit the common CRLF encoding without consuming raster bytes.
    p=i+1
    if h[i:i+2]==b'\r\n' and len(data)-(p+1)==w*ht:
        p+=1
    if not (1<=w<=2048 and 1<=ht<=2048 and w*ht<=MAX_PIXELS and len(data)-p==w*ht):
        raise ValueError('PGM shape or payload is outside limits')
    pixels=np.frombuffer(data,dtype=np.uint8,offset=p,count=w*ht).reshape(ht,w)
    canonical=f'P5\n{w} {ht}\n255\n'.encode()+pixels.tobytes()
    return pixels,canonical


def read_ros_yaml(raw: bytes, *, require_mode: bool = False) -> dict:
    """Read bounded trinary ROS map metadata with a local PGM image name."""
    text=_small(raw,MAX_YAML).decode('utf-8')
    try:
        tokens=list(yaml.scan(text))
        denied=(yaml.tokens.AliasToken,yaml.tokens.AnchorToken,yaml.tokens.TagToken,yaml.tokens.DirectiveToken)
        if len(tokens)>80 or any(isinstance(t,denied) for t in tokens):
            raise ValueError('unexpected YAML structure')
        node=yaml.compose(text,Loader=yaml.SafeLoader)
        if (not isinstance(node,yaml.MappingNode) or len(node.value) not in (6, 7)
                or len({k.value for k,v in node.value if isinstance(k,yaml.ScalarNode)})!=len(node.value)):
            raise ValueError('unknown map metadata structure')
        for k,v in node.value:
            if k.value=='origin':
                if not isinstance(v,yaml.SequenceNode) or len(v.value)!=3 or not all(
                        isinstance(x,yaml.ScalarNode) for x in v.value):
                    raise ValueError('origin needs three numeric values')
            elif not isinstance(v,yaml.ScalarNode):
                raise ValueError('metric values must be scalars')
        cfg=yaml.safe_load(text)
        if not require_mode:
            cfg.setdefault("mode", "trinary")
    except (TypeError,ValueError,RecursionError,yaml.YAMLError) as exc:
        raise ValueError('invalid metric YAML') from exc
    if (set(cfg)!={'image','resolution','origin','mode','negate','occupied_thresh','free_thresh'}
            or type(cfg['image']) is not str or NAME.fullmatch(cfg['image']) is None
            or type(cfg['negate']) is not int or cfg['mode']!='trinary'
            or not all(_same_numeric(cfg[k]) for k in ('resolution','occupied_thresh','free_thresh'))
            or cfg['negate'] not in (0, 1)
            or not 0 <= cfg['free_thresh'] < cfg['occupied_thresh'] <= 1
            or cfg['resolution'] <= 0
            or not all(_same_numeric(v) for v in cfg['origin'])
            or abs(cfg['origin'][2])>math.pi):
        raise ValueError('unsupported units, occupancy thresholds or absolute/nonfinite map frame')
    cfg['resolution']=float(cfg['resolution'])
    cfg['origin']=[0. if x==0. else float(x) for x in cfg['origin']]
    return cfg


def resolve_ros_map(path: Path) -> tuple[Path, Path]:
    """Resolve the PGM sibling only after validating the bounded YAML."""
    metadata = path.resolve(strict=True)
    with metadata.open('rb') as stream:
        cfg = read_ros_yaml(stream.read(MAX_YAML + 1), require_mode=True)
    return (metadata.parent / cfg['image']).resolve(strict=True), metadata
