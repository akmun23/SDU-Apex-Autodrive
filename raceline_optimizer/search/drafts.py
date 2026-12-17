"""Private, explicitly unverified native state for resuming a paid candidate."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile,ZipFile

import numpy as np
from raceline_optimizer.verify.replay import literal_ticks
from raceline_optimizer.search.shooting import admissible


@dataclass(frozen=True)
class CandidateID:
    model: str
    map: str
    route: str
    parent: str
    fingerprint: str
    target_ms: int
    policy: str='literal-native-phase-v1'

    def metadata(self):
        for v in (self.model,self.map,self.route,self.parent,self.fingerprint):
            if (not isinstance(v,str) or len(v)!=64
                    or any(c not in "0123456789abcdef" for c in v)):
                raise ValueError("invalid pending candidate identity")
        if type(self.target_ms) is not int or self.target_ms<=0:
            raise ValueError("invalid pending candidate target")
        if not isinstance(self.policy,str) or not 1<=len(self.policy)<=100:
            raise ValueError('invalid pending draft policy')
        return {"schema":"unverified-native-draft-v1","model":self.model,
                "map":self.map,"route":self.route,"parent":self.parent,
                "fingerprint":self.fingerprint,"target_ms":self.target_ms,"policy":self.policy}


def validated(identity,q,ticks):
    t=np.asarray(ticks)
    if t.ndim!=1 or not np.issubdtype(t.dtype,np.integer):
        raise ValueError("invalid literal draft ticks")
    ns=literal_ticks(t.tolist())
    key=hashlib.sha256(np.asarray(ns,dtype='<i8').tobytes()).hexdigest()
    data=np.asarray(q)
    if (key!=identity.fingerprint or sum(ns)!=identity.target_ms
            or data.shape!=(len(ns),23) or data.dtype!=np.dtype('<f8')
            or not admissible(data)):
        raise ValueError("invalid pending candidate state")
    return np.ascontiguousarray(data),ns


def save_draft(path,identity,q,ticks):
    """Atomically replace a pending path, never a proof artifact."""
    path=Path(path)
    if not path.name.endswith(".pending.npz"):
        raise ValueError("pending draft path must end in .pending.npz")
    meta=json.dumps(identity.metadata(),sort_keys=True,separators=(',',':'),allow_nan=False)
    data,ns=validated(identity,q,ticks)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.pending-native-',delete=False) as out:
        optional=Path(out.name)
        try:
            np.savez_compressed(out,metadata=np.array(meta),q=data,ticks=np.array(ns,dtype='<i8'))
            out.flush()
            os.fsync(out.fileno())
            os.replace(optional,path)
        finally:
            optional.unlink(missing_ok=True)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def load_draft(path,expected):
    """Load only the exact pending attempt under the current proved parent."""
    path=Path(path)
    if not path.name.endswith(".pending.npz"):
        raise ValueError("pending draft path must end in .pending.npz")
    with path.open('rb') as raw:
        with ZipFile(raw) as archive:
            sizes=archive.infolist()
            if (len(sizes)!=3 or {f.filename for f in sizes}!={'metadata.npy','q.npy','ticks.npy'}
                    or sum(f.file_size for f in sizes)>2_000_000):
                raise ValueError("invalid pending draft container")
            headers={}
            for info in sizes:
                with archive.open(info) as entry:
                    version=np.lib.format.read_magic(entry)
                    reader={ (1,0):np.lib.format.read_array_header_1_0,
                             (2,0):np.lib.format.read_array_header_2_0}.get(version)
                    if reader is None:raise ValueError("invalid pending draft array version")
                    shape,order,dtype=reader(entry)
                    if dtype.hasobject or order or any(d>2_000_000 for d in shape):
                        raise ValueError("invalid pending draft array shape")
                    count=math.prod(shape)
                    if count*dtype.itemsize!=info.file_size-entry.tell():
                        raise ValueError("incorrect pending draft array byte count")
                    headers[info.filename]=(shape,dtype)
            ticks_shape,ticks_dtype=headers['ticks.npy']
            q_shape,q_dtype=headers['q.npy']
            txt_shape,txt_dtype=headers['metadata.npy']
            if (len(ticks_shape)!=1 or len(q_shape)!=2 or q_shape!=(ticks_shape[0],23)
                    or q_dtype!=np.dtype('<f8') or ticks_dtype!=np.dtype('<i8')
                    or txt_shape!=() or txt_dtype.kind!='U' or txt_dtype.itemsize>4096):
                raise ValueError("wrong pending draft array contract")
        raw.seek(0)
        with np.load(raw,allow_pickle=False) as src:
            txt=src['metadata']
            if txt.shape!=() or txt.dtype.kind!='U' or str(txt)!=json.dumps(
                    expected.metadata(),sort_keys=True,separators=(',',':'),allow_nan=False):
                raise ValueError("pending draft identity differs")
            return validated(expected,src['q'],src['ticks'])


def matching_speed_drafts(folder, *, model, map_sha, route, parent, target_ms):
    """Enumerate validated, same-parent warm starts under a current caller proof."""
    families=('wide-transfer-2','sector-transfer','wide-transfer-3','single-hold')
    if not folder.is_dir():return
    prefix=f"speed-{parent[:16]}-"
    suffix=".pending.npz"
    try:paths=sorted(folder.glob(prefix+'*'+suffix))
    except OSError:return
    for path in paths:
        fp=path.name[len(prefix):-len(suffix)]
        if len(fp)!=64 or any(ch not in '0123456789abcdef' for ch in fp):continue
        for family in families:
            expected=CandidateID(model,map_sha,route,parent,fp,target_ms,
                                 'literal-native-phase-v2/'+family)
            try:
                q,N=load_draft(path,expected)
            except (ValueError,OSError,BadZipFile,EOFError):
                continue
            yield path,family,q,N,fp
            break


def margin_draft_spec(model,map_sha,route,parent,ticks,family,sector,gain):
    # The suffix identifies the objective: several margin attempts have the
    # very same schedule and parent but do not share the same warm start.
    if family=='floor':
        valid=sector is None and gain in (.5,1.5,.2)
    elif family=='regional':
        valid=type(sector) is int and 0<=sector<4 and gain in (.5,1.5,.2)
    elif family=='regional-tail':
        valid=sector is None and gain in (2.8,2.1)
    else:
        valid=False
    if not valid:raise ValueError("invalid pending margin objective")
    s='all' if sector is None else str(sector)
    step=int(round(gain*1000))
    ticks=literal_ticks(ticks)
    fp=hashlib.sha256(np.asarray(ticks,dtype='<i8').tobytes()).hexdigest()
    ident=CandidateID(model,map_sha,route,parent,fp,sum(ticks),f'literal-native-margin-v1/{family}/{s}/{step}')
    name=f"margin-{parent[:16]}-{family}-{s}-{step}.pending.npz"
    return ident,name


def matching_margin_drafts(folder, *, model,map_sha,route,parent,ticks):
    if not folder.is_dir():return
    keys=[('floor',None,g) for g in (.5,1.5,.2)]
    keys.extend(('regional',s,g) for s in range(4) for g in (.5,1.5,.2))
    keys.extend(('regional-tail',None,g) for g in (2.8,2.1))
    for family,sector,gain in keys:
        ident,name=margin_draft_spec(model,map_sha,route,parent,ticks,family,sector,gain)
        path=folder/name
        try:q,N=load_draft(path,ident)
        except (ValueError,OSError,BadZipFile,EOFError):
            continue
        if tuple(ticks)==N:
            yield family,sector,gain,q


def direct_draft_spec(model,map_sha,route,parent,ticks):
    """The literal clock vector and algorithm version identify a direct cut."""
    ticks=literal_ticks(ticks)
    target=sum(ticks)
    fp=hashlib.sha256(np.asarray(ticks,dtype='<i8').tobytes()).hexdigest()
    ident=CandidateID(model,map_sha,route,parent,fp,target,'literal-native-direct-v1')
    return ident,f'direct-{parent[:16]}-{target}-{fp}.pending.npz'


def matching_direct_drafts(folder, *, model,map_sha,route,parent,parent_ms,poll):
    """Find same-parent drafts; caller must also regenerate their advance schedule."""
    if not folder.is_dir():return
    prefix=f'direct-{parent[:16]}-'
    suffix='.pending.npz'
    try:paths=list(folder.glob(prefix+'*'+suffix))
    except OSError:return
    ranked=[]
    for path in paths:
        poll()
        encoded,sep,fp=path.name[len(prefix):-len(suffix)].partition('-')
        if (not sep or not encoded.isascii() or not encoded.isdecimal() or len(encoded)>6
                or len(fp)!=64 or any(c not in '0123456789abcdef' for c in fp)):
            continue
        target=int(encoded)
        if not 0<target<parent_ms or str(target)!=encoded:continue
        ranked.append((-target,fp,path))
    # Resume the smallest outstanding cut first; filename text is not a
    # numeric order, and equal-target alternatives have a stable SHA order.
    for neg_target,fp,path in sorted(ranked):
        poll()
        target=-neg_target
        ident=CandidateID(model,map_sha,route,parent,fp,target,'literal-native-direct-v1')
        try:q,ticks=load_draft(path,ident)
        except (ValueError,OSError,BadZipFile,EOFError):continue
        yield target,q,ticks,path
