"""One private offline map-input job. No network, shell, client paths or warm discovery.

Uploads are data, never native artifacts, optimizer checkpoints, proof, or a Unity
direction reference. A job may only consume its own cleaned inputs and the fixed
local solver. A separate local catalog may give new revisions separate job roots.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import struct
import sys
import tempfile
import threading
import time
import uuid
import zipfile
import zlib

import numpy as np
import yaml

if __package__:
    from . import optimizer_session as _session
else:
    import optimizer_session as _session

_canonical, _flock, _open_private, _private_dir = (_session._canonical, _session._flock,
                                                   _session._open_private, _session._private_dir)
_regular, _same_inode, _sync_dir = _session._regular, _session._same_inode, _session._sync_dir
read_json, write_json = _session.read_json, _session.write_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MAX_PGM = 4 * 1024**2
MAX_YAML = 4096
MAX_SEED = 4 * 1024**2
MAX_PACKETS = 1024
SCHEMA = 'sdu-private-map-input/v1'
PRACTICE_PGM = '0c39e17b3ae88ca70067c76c830c6de542af08c149f0616c06c9de227d79d016'
METRIC = dict(mode='trinary', resolution=.05, origin=[-3.68, -8.49, 0.],
              negate=0, occupied_thresh=.65, free_thresh=.25)
SOURCE_FILES = ('f1tenth_mpc/src/unity_source_plant.cpp','f1tenth_mpc/src/unity_source_plant_c.cpp',
                'f1tenth_mpc/include/unity_source_plant.hpp','f1tenth_mpc/include/unity_source_plant_c.h',
                'tools/raceline/build_mapped_raceline.py','raceline_optimizer/command_ocp_kernel.cpp')
STAGES = {'centerline_and_geometry','periodic_bootstrap','source_seed_validation','adaptive_minimum_time_search'}
TERMINAL = {'plateau','no_validated_raceline','search_domain_reached'}
PHASES = {'ready','running','pausing','paused','finished','failed'}
_SEED_SCHEMA = 'production-command-ocp/v1'
_REQUIRED = {'schema','state','controls','dt_s'}
_OPTIONAL = {'source_sha256','iteration','lap_time_s','max_constraint_violation'}
def _pgm_header(data):
    # Linear scanner; bound comments/header and never skip any raster samples.
    header=data[:1024]
    i=0
    tokens=[]
    for _ in range(4):
        while i<len(header):
            if header[i] in b' \t\n\r':
                i+=1
            elif header[i]==35:
                end=header.find(b'\n',i+1)
                if end<0: raise ValueError('invalid PGM comment')
                i=end+1
            else:
                break
        start=i
        while i<len(header) and header[i] not in b' \t\r\n#': i+=1
        tokens.append(header[start:i])
    if (tokens[0]!=b'P5' or tokens[-1]!=b'255' or not all(
            re.fullmatch(rb'[1-9][0-9]{0,4}',t) for t in tokens[1:3])
            or i==len(header) or header[i] not in b' \t\r\n'):
        raise ValueError('map must be binary 8-bit P5 PGM')
    return int(tokens[1]),int(tokens[2]),i+(2 if header[i:i+2]==b'\r\n' else 1)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _bytes(data, limit, field):
    if type(data) is not bytes or not 0 < len(data) <= limit:
        raise ValueError(f'{field} missing or over its size limit')
    return data


def _map(pgm, raw_yaml):
    _bytes(pgm, MAX_PGM, 'map PGM')
    # Split the bounded ASCII header, not binary samples (first pixel can be LF or '#').
    w,h,offset=_pgm_header(pgm)
    if not (w >= 2 and h >= 2 and w*h == len(pgm)-offset):
        raise ValueError('PGM dimensions do not match samples')
    image = f'P5\n{w} {h}\n255\n'.encode() + pgm[offset:]
    if _sha(image) != PRACTICE_PGM:
        raise ValueError('Map revision is not locally approved. Only Practice is enabled; IROS is on hold.')
    text = _bytes(raw_yaml, MAX_YAML, 'map YAML').decode('utf-8')
    try:
        # A ROS map is flat; prohibit aliases, custom tags, directives, duplicates
        # and excessive nesting before constructing any objects.
        tokens = list(yaml.scan(text))
        if (len(tokens) > 80 or any(isinstance(t, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken,
                yaml.tokens.TagToken, yaml.tokens.DirectiveToken)) for t in tokens)):
            raise ValueError('unexpected YAML structure')
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        if (not isinstance(node,yaml.MappingNode) or len(node.value) != 7
                or len({k.value for k,v in node.value if isinstance(k,yaml.ScalarNode)}) != 7
                or any(not isinstance(v,(yaml.ScalarNode,yaml.SequenceNode)) or
                       isinstance(v,yaml.SequenceNode) and (len(v.value)!=3 or not all(
                          isinstance(i,yaml.ScalarNode) for i in v.value)) for k,v in node.value)):
            raise ValueError('invalid map metadata keys')
        cfg = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError, TypeError, RecursionError):
        raise ValueError('invalid ROS map YAML') from None
    if (set(cfg) != set(METRIC)|{'image'} or type(cfg['image']) is not str
            or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_. -]{0,116}\.pgm', cfg['image'], re.I)
            or cfg['mode'] != 'trinary' or type(cfg['negate']) is not int
            or not all(type(cfg[k]) in (int,float) for k in ('resolution','occupied_thresh','free_thresh'))
            or type(cfg['origin']) is not list or not all(type(x) in (float,int) for x in cfg['origin'])
            or {k:cfg[k] for k in METRIC} != METRIC):
        raise ValueError('map metadata does not match the approved Practice metric frame')
    return image, (json.dumps(dict(METRIC,image='map.pgm'),sort_keys=True)+'\n').encode()


def _npy_member(z, info):
    name = info.filename.removesuffix('.npy')
    if (name not in _REQUIRED|_OPTIONAL or info.filename != name+'.npy' or info.flag_bits & 1
            or info.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)
            or info.file_size < 32 or info.file_size > (MAX_PACKETS+1)*21*8+2048):
        raise ValueError('unexpected or oversized member in command seed')
    # np.load must not allocate from untrusted NPY shape/dtype: check declared
    # shape AND exact payload length before exposing these bytes to NumPy.
    with z.open(info) as raw:
        data = raw.read(info.file_size+1)
    stream = io.BytesIO(data)
    form = np.lib.format
    version = form.read_magic(stream)
    reader = {(1,0):form.read_array_header_1_0,(2,0):form.read_array_header_2_0}.get(version)
    if reader is None:
        raise ValueError('unsupported NPY encoding')
    shape, _, dt = reader(stream, max_header_size=1024)
    if name in ('state','controls'):
        if (len(shape)!=2 or shape[0] != (21 if name=='state' else 2) or
                not 30<=shape[1]<=MAX_PACKETS+int(name=='state') or dt.kind!='f' or dt.itemsize not in (4,8)):
            raise ValueError('invalid state/control dimensions or type')
    else:
        if shape != ():
            raise ValueError('invalid scalar in command seed')
        if name in ('schema','source_sha256'):
            if dt.kind!='U' or not 4<=dt.itemsize<=512:
                raise ValueError('invalid command seed string type')
        elif dt.kind not in 'iuf' or dt.itemsize not in (1,2,4,8):
            raise ValueError('invalid command seed scalar type')
    if stream.tell()+math.prod(shape)*dt.itemsize != len(data):
        raise ValueError('NPY data length does not match its header')
    stream.seek(0)
    arr = np.load(stream, allow_pickle=False, max_header_size=1024)
    if dt.kind not in 'US' and not np.isfinite(arr).all():
        raise ValueError('nonfinite command seed')
    return name, arr


def _seed(data):
    _bytes(data, MAX_SEED, 'command seed')
    try:
        # Cap central-directory records before ZipFile constructs its member list.
        # Small np.savez files need no archive-level ZIP64 or comments.
        if len(data)<22: raise ValueError('invalid ZIP tail')
        tag,disk,index_disk,n_disk,n_total,cd_len,cd_offset,comment = struct.unpack('<4s4H2LH',data[-22:])
        if (tag!=b'PK\x05\x06' or disk or index_disk or comment or not len(_REQUIRED)<=n_disk==n_total<=len(_REQUIRED|_OPTIONAL)
                or cd_len>4096 or cd_offset+cd_len!=len(data)-22):
            raise ValueError('unexpected command archive structure')
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if (len(members)>len(_REQUIRED|_OPTIONAL) or len({s.filename for s in members})!=len(members)
                    or sum(i.file_size for i in members)>2*1024**2):
                raise ValueError('invalid command seed archive')
            values = dict(_npy_member(archive, i) for i in members)
        if not _REQUIRED <= values.keys() or values['schema'].item()!=_SEED_SCHEMA or values['dt_s'].item()!=.025:
            raise ValueError('requires production-command-ocp/v1 NPZ at 40 Hz')
        x, u = (np.ascontiguousarray(values[k], dtype='<f8') for k in ('state','controls'))
        if (x.shape[1]!=u.shape[1]+1 or np.max(np.abs(x))>1.e6 or
                np.max(np.abs(u[0]))>math.pi/6+1e-8 or np.min(u[1]) < .001-1e-8 or np.max(u[1])>1.+1e-8):
            raise ValueError('invalid state or commanded actuator range')
        # Only replay inputs survive normalization. No claimed source, lap,
        # checkpoint path, result or validation metadata is accepted as evidence.
        out = io.BytesIO()
        np.savez(out, schema=_SEED_SCHEMA, state=x, controls=u, dt_s=.025)
        return out.getvalue()
    except (ValueError,TypeError,KeyError,OverflowError,EOFError,OSError,zipfile.BadZipFile,RuntimeError,zlib.error,struct.error) as err:
        raise ValueError('invalid command witness NPZ') from err


def _put(path, data):
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o400)


def _identity(p):
    st = _canonical(p).stat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.geteuid() or st.st_mode & 0o077:
        raise ValueError('unsafe campaign directory')
    return [st.st_dev,st.st_ino]


def _files_digest():
    # Bind solver, policy and C++ source used by the private driver, but never
    # discover map/history/trajectory data through these module directories.
    files = sorted(HERE.glob('*.py')) + [HERE/'command_ocp_kernel.cpp', HERE/'clearance_policy.json',
                                          *(REPO/r for r in SOURCE_FILES)]
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(REPO).as_posix().encode()+b'\0')
        h.update(hashlib.sha256(_regular(p).read_bytes()).digest())
    return h.hexdigest()


class InputCampaignManager:
    """One local, owner-only, immutable selection. HTTP only passes bytes/verbs."""
    def __init__(self, root):
        p = Path(root).absolute()
        _canonical(p, exists=False)
        if p.is_relative_to(REPO) or REPO.is_relative_to(p):
            raise ValueError('choose a private job outside the checkout')
        self.root = _private_dir(p)
        self.root_id=self.root.stat()
        self.control = self.root/'.inputs-control'
        self.owner = self.root/'.inputs-owner'
        self.job = self.root/'job'
        self.state = self.job/'state.json'
        self.bundle = self.job/'inputs'
        self.work = self.job/'run'
        self.engine = self.job/'engine'
        with self._control():
            if any(p.name not in {'.inputs-control','.inputs-owner','job'} for p in self.root.iterdir()):
                raise ValueError('will not adopt a nonempty directory')
            if self.job.exists() or self.job.is_symlink():
                self._load()

    @contextlib.contextmanager
    def _control(self):
        if not _same_inode(_canonical(self.root).stat(),self.root_id):
            raise ValueError('input job directory changed')
        fd = _open_private(self.control)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX)
            if (not _same_inode(_canonical(self.root).stat(),self.root_id)
                    or not _same_inode(os.fstat(fd),self.control.stat(follow_symlinks=False))):
                raise ValueError('input job directory or lock changed')
            yield
        finally:
            os.close(fd)

    def _owner(self):
        fd = _open_private(self.owner)
        if _flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB):
            return fd
        os.close(fd)
        return None

    def _load(self):
        _identity(self.job)
        st = read_json(self.state)
        if (set(st)!={'schema','id','manifest','phase','stage','token'} or st['schema']!=SCHEMA
            or not re.fullmatch('[a-f0-9]{32}',str(st['id'])) or not re.fullmatch('[a-f0-9]{64}',str(st['manifest']))
            or st['phase'] not in PHASES or (st['token'] is not None and not re.fullmatch('[a-f0-9]{32}',str(st['token'])))
            or (st['token'] is not None) != (st['phase'] in ('running','pausing'))
            or st['stage'] not in STAGES|TERMINAL|{'input_ready','starting','interrupted','engine_failed','seed_rejected','paused_at_checkpoint'}):
            raise ValueError('invalid input campaign state')
        return st

    def _verify(self,st,*,full=False):
        _identity(self.bundle)
        mp = _regular(self.bundle/'manifest.json')
        if _sha(mp.read_bytes()) != st['manifest']:
            raise ValueError('input manifest changed')
        m = read_json(mp)
        if (m.get('schema')!=SCHEMA or m.get('id')!=st['id'] or m.get('mode') not in ('cold','seeded')
                or m.get('work')!=_identity(self.work) or m.get('engine')!=_identity(self.engine)):
            raise ValueError('workspace or immutable inputs replaced')
        files = m['files']
        expected = {'map.pgm','map.yaml'} | ({'seed.npz'} if m['mode']=='seeded' else set())
        if set(files)!=expected or files['map.pgm']!=PRACTICE_PGM:
            raise ValueError('invalid input bundle')
        for name,val in files.items():
            f = _regular(self.bundle/name)
            if f.stat().st_size>MAX_SEED or _sha(f.read_bytes())!=val:
                raise ValueError('input payload changed')
        if full:
            if _files_digest()!=m['code']:
                raise ValueError('optimizer changed; prepare a new revision')
            for name in SOURCE_FILES:
                if _regular(self.engine/name).read_bytes()!=_regular(REPO/name).read_bytes():
                    raise ValueError('private engine source has changed')
        return m

    def create(self,map_pgm,map_yaml,seed_npz=None):
        with self._control():
            if self.job.exists() or self.job.is_symlink():
                raise RuntimeError('existing campaign is immutable; create a new revision')
            image,meta = _map(map_pgm,map_yaml)
            values = {'map.pgm':image,'map.yaml':meta}
            if seed_npz is not None:
                values['seed.npz']=_seed(seed_npz)
            with tempfile.TemporaryDirectory(prefix='.prepare-',dir=self.root) as tmp:
                j=Path(tmp)/'job'
                j.mkdir(mode=0o700)
                bundle, work, engine = (j/n for n in ('inputs','run','engine'))
                for p in (bundle,work,engine):
                    p.mkdir(mode=0o700)
                for name,data in values.items():
                    _put(bundle/name,data)
                for name in SOURCE_FILES:
                    f = engine/name
                    f.parent.mkdir(parents=True,exist_ok=True)
                    _put(f,_regular(REPO/name).read_bytes())
                ident=uuid.uuid4().hex
                m=dict(schema=SCHEMA,id=ident,mode='cold' if seed_npz is None else 'seeded',
                       files={name:_sha(data) for name,data in values.items()},
                       work=_identity(work),engine=_identity(engine),code=_files_digest())
                write_json(bundle/'manifest.json',m,new=True)
                (bundle/'manifest.json').chmod(0o400)
                st=dict(schema=SCHEMA,id=ident,manifest=_sha((bundle/'manifest.json').read_bytes()),
                        phase='ready',stage='input_ready',token=None)
                write_json(j/'state.json',st,new=True)
                for d in sorted((p for p in j.rglob('*') if p.is_dir()),key=lambda p:-len(p.parts)):
                    _sync_dir(d)
                _sync_dir(j)
                os.rename(j,self.job)
                _sync_dir(self.root)
            return self._snapshot(st)

    def _recover(self,st):
        if st['phase'] in ('running','pausing'):
            fd=self._owner()
            if fd is not None:
                try:
                    st.update(phase='paused',stage='interrupted',token=None)
                    write_json(self.state,st)
                finally:
                    os.close(fd)
        return st

    def _progress(self,m):
        """Use only the engine's independently exported and bound best, never its proposals."""
        p=self.work/'optimizer.json'
        if not p.exists():
            return None,None,None
        info=read_json(p)
        c=info.get('contract',{})
        if (info.get('schema')!='sdu-map-optimizer/v1' or info.get('source_only') is not True
                or info.get('global_minimum_proven') is not False or info.get('runtime_promoted') is not False
                or c.get('image_sha256')!=m['files']['map.pgm'] or c.get('metadata_sha256')!=m['files']['map.yaml']
                or c.get('command_seed_sha256')!=m['files'].get('seed.npz') or c.get('required_margin_m')!=.05
                or c.get('expected_winding')!=-1 or c.get('direction')!='clockwise'
                or not re.fullmatch('[a-f0-9]{64}',str(c.get('source_sha256')))):
            raise ValueError('foreign optimizer checkpoint')
        stage=info.get('stage') if info.get('stage') in STAGES else None
        lap=info.get('best_lap_s')
        if lap is None:
            return stage,None,None
        mp=Path(info['best_manifest'])
        if not mp.is_relative_to(self.work/'exports') or mp.name!='manifest.json':
            raise ValueError('foreign source evidence')
        record=read_json(mp)
        files=record['files']
        wp,rp=Path(files['witness']),Path(files['validation'])
        if wp.parent!=mp.parent or rp.parent!=mp.parent or wp.name!='witness.npz' or rp.name!='report.json':
            raise ValueError('foreign exported proof')
        report=read_json(rp)
        slack=report.get('rollout',{}).get('minimum_1ms_footprint_slack_m')
        if (type(lap) not in (float,int) or not math.isfinite(lap) or lap<=0 or
                any(record.get(k) is not False for k in ('unity_validated','mpc_validated','runtime_promoted'))
                or record.get('source_only') is not True or report.get('status')!='source_witness_passed'
                or not record.get('source_plant_sha256')==report.get('source_plant_sha256')==c['source_sha256']
                or type(slack) not in (int,float) or not math.isfinite(slack) or slack < -1e-6
                or report.get('required_margin_m')!=.05 or report.get('map_sha256')!=m['files']['map.pgm']
                or not lap==record.get('lap_s')==report.get('trial_lap_s')
                or _sha(_regular(wp).read_bytes())!=record.get('witness_sha256')):
            raise ValueError('best is not bound to independently checked source evidence')
        return stage,lap,slack

    @property
    def workspace(self):
        """For authorized local instrumentation; never accept an HTTP-selected path."""
        return self.work

    @property
    def can_replace(self):
        """Even failed UI evidence cannot hide a still-running solver from the catalog."""
        with self._control():
            fd=self._owner()
            if fd is None:
                return False
            os.close(fd)
            if self.job.exists():
                self._verify(self._load())
            return True

    def _measure(self,m):
        # Called after durable, independently verified publication, in the only
        # solver process. The elapsed clock starts at the user's first Start,
        # not at compile completion. It includes pauses / dashboard restarts.
        _,lap,_=self._progress(m)
        if lap is None:
            return
        clock=read_json(self.job/'clock.json')
        if clock.get('id')!=m['id'] or type(clock.get('start_wall_ns')) is not int:
            raise ValueError('invalid benchmark clock')
        elapsed=(time.time_ns()-clock['start_wall_ns'])/1e9
        if elapsed<0:
            raise ValueError('wall clock moved before campaign start')
        marks=clock.get('milestones_wall_s',{})
        for name,threshold in (('first_valid',math.inf),('within_1pct',4.8480000001),
                               ('within_one_hold',4.8250000001),('match_4_800',4.8000000001)):
            if name not in marks and lap<=threshold:
                marks[name]=elapsed
        clock['milestones_wall_s']=marks
        write_json(self.job/'clock.json',clock)

    def _snapshot(self,st):
        out=dict(phase='empty',mode=None,id=None,actions=[],best_lap_s=None,best_reserve_m=None,milestones_wall_s={},source_only=True,stage=None)
        if st is None:
            return out
        out.update(phase=st['phase'],stage=st['stage'],id=st['id'])
        try:
            m=self._verify(st)
            out['mode']=m['mode']
            stage,lap,reserve=self._progress(m)
            out.update(best_lap_s=lap,best_reserve_m=reserve)
            if lap is not None and (self.job/'clock.json').exists():
                clock=read_json(self.job/'clock.json')
                marks=clock.get('milestones_wall_s',{})
                if (clock.get('id')!=m['id'] or not isinstance(marks,dict) or not set(marks)<=
                        {'first_valid','within_1pct','within_one_hold','match_4_800'} or not all(
                        type(v) in (float,int) and math.isfinite(v) and v>=0 for v in marks.values())):
                    raise ValueError('invalid benchmark measurements')
                out['milestones_wall_s']=marks
            if stage and st['phase'] in ('running','pausing'):
                out['stage']=stage
            out['actions']={'ready':['start'],'running':['pause'],'paused':['resume']}.get(st['phase'],[])
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            out.update(phase='failed',stage='evidence_changed',actions=[])
        return out

    def status(self):
        with self._control():
            return self._snapshot(self._recover(self._load()) if self.job.exists() else None)

    def _spawn(self,fd,token):
        log=_open_private(self.job/'worker.log',append=True)
        try:
            env=dict(os.environ)
            for k in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP','LD_PRELOAD','LD_LIBRARY_PATH'):
                env.pop(k,None)
            proc=subprocess.Popen([sys.executable,'-E','-s','-B',str(HERE/'optimizer_input_campaign.py'),
                                    '--worker',str(self.root),str(fd),token],
                    cwd=self.job,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                    pass_fds=(fd,),start_new_session=True)
            threading.Thread(target=proc.wait,daemon=True).start()
        finally:
            os.close(log)

    def action(self,name):
        if name not in ('start','pause','resume'):
            raise ValueError('unrecognized action')
        with self._control():
            if not self.job.is_dir():
                raise RuntimeError('select approved inputs first')
            st=self._recover(self._load())
            if name not in self._snapshot(st)['actions']:
                raise RuntimeError('action is unavailable for this campaign')
            if name=='pause':
                st['phase']='pausing'
                write_json(self.state,st)
                return self._snapshot(st)
            fd=self._owner()
            if fd is None:
                raise RuntimeError('worker is finishing')
            try:
                self._verify(st,full=True)
                if name=='start':
                    clock=self.job/'clock.json'
                    if clock.exists() or clock.is_symlink():
                        # A crash can land after first-clock fsync and before
                        # state publication. Reuse that exact start, never reset it.
                        old=read_json(clock)
                        if (set(old)!={'id','start_wall_ns','milestones_wall_s'} or old['id']!=st['id']
                                or type(old['start_wall_ns']) is not int or not 0<old['start_wall_ns']<=time.time_ns()
                                or old['milestones_wall_s']!={} or any(self.work.iterdir())):
                            raise ValueError('will not adopt a foreign start clock or nonempty run')
                    else:
                        if any(self.work.iterdir()):
                            raise ValueError('expected empty first-start workspace')
                        write_json(clock,dict(id=st['id'],start_wall_ns=time.time_ns(),milestones_wall_s={}),new=True)
                st.update(phase='running',stage='starting',token=uuid.uuid4().hex)
                write_json(self.state,st)
                try:
                    self._spawn(fd,st['token'])
                except (ValueError,OSError):
                    st.update(phase='failed',stage='engine_failed',token=None)
                    write_json(self.state,st)
                return self._snapshot(st)
            finally:
                os.close(fd)

    def _run_engine(self,m,cancel):
        # The private build root has exactly the four production source files
        # and map geometry helper; no runtime, Unity exports or archived lines.
        # This process is detached and single-purpose; never mutate GUI globals.
        import track_optimizer as driver
        from private_native_build import prepare_private_native
        if not (self.engine/'build_task').exists():
            report=prepare_private_native(self.engine)
            write_json(self.job/'native_preparation.json',report,new=not (self.job/'native_preparation.json').exists())
        if cancel(): raise KeyboardInterrupt
        driver.REPO=self.engine
        image,metadata,config=driver.resolve_map(self.bundle/'map.pgm', self.bundle/'map.yaml')
        save=driver.save_json_checkpoint
        last=[None]
        def save_and_measure(path,record):
            save(path,record)
            if (path==self.work/'optimizer.json' and record.get('best_manifest') is not None
                    and last[0]!=record['best_manifest']):
                self._measure(m)
                last[0]=record['best_manifest']
        driver.save_json_checkpoint=save_and_measure
        return driver.run_track(image=image,metadata=metadata,config=config,output=self.work,
                                workers=min(8,os.cpu_count() or 1),driving_reference=None,
                                command_seed=self.bundle/'seed.npz' if m['mode']=='seeded' else None,
                                hybrid_time=True,time_sectors=12,margin=.05,cancel=cancel)

    def worker(self,fd,token):
        if fd<3 or not re.fullmatch('[a-f0-9]{32}',token) or not _same_inode(
                    os.fstat(fd),self.owner.stat(follow_symlinks=False)):
            raise ValueError('not the active worker')
        probe=self._owner()
        if probe is not None:
            os.close(probe)
            raise ValueError('missing inherited ownership lock')
        if not _flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB):
            raise ValueError('wrong ownership lock')
        os.set_inheritable(fd,False)
        os.umask(0o077)
        def checked():
            s=self._load()
            if s['phase'] not in ('running','pausing') or s['token']!=token:
                raise ValueError('session owner changed')
            return s
        next_poll=0.
        paused=False
        def cancellation():
            nonlocal next_poll,paused
            now=time.monotonic()
            if not paused and now>=next_poll:
                with self._control():
                    paused=checked()['phase']=='pausing'
                next_poll=now+.2
            return paused
        m={}
        try:
            with self._control():
                st=checked()
                m=self._verify(st,full=True)
            if cancellation():
                raise KeyboardInterrupt
            result=self._run_engine(m,cancellation)
            if result.get('status') not in TERMINAL:
                raise ValueError('unrecognized engine result')
            with self._control():
                st=checked()
                self._progress(m)
                st.update(phase='finished',stage=result['status'],token=None)
                write_json(self.state,st)
        except KeyboardInterrupt:
            with self._control():
                st=checked()
                st.update(phase='paused',stage='paused_at_checkpoint',token=None)
                write_json(self.state,st)
        except Exception as exc:
            reason='seed_rejected' if m.get('mode')=='seeded' and isinstance(exc,ValueError) and str(exc) in (
                'provided command seed fails current map/source certification',
                'only clockwise racelines may be exported') else 'engine_failed'
            with self._control():
                st=checked()
                st.update(phase='failed',stage=reason,token=None)
                write_json(self.state,st)
            raise
        finally:
            os.close(fd)


if __name__=='__main__':
    if len(sys.argv)!=5 or sys.argv[1]!='--worker':
        raise SystemExit('Internal worker only. Start the dashboard to select inputs.')
    InputCampaignManager(sys.argv[2]).worker(int(sys.argv[3]),sys.argv[4])
