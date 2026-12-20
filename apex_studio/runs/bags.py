"""Bounded local bag inspection. No ROS runtime, subprocesses or publishers."""
from __future__ import annotations

import bisect
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import struct
import sys
import time
import zlib
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    import numpy as np

MAGIC=b'\x89MCAP0\r\n'
MAX_FILE=1 << 30
MAX_PARTS=16
MAX_RECORD=32 << 20
MAX_EXPANDED=2 << 30
MAX_MESSAGES=2_000_000
MAX_RECORDS=3_000_000
MAX_TOPICS=512
MAX_SAMPLES=20_000
MAX_SERIES_SAMPLES=200_000
MAX_ARRAY_FIELDS=64
MAX_BAG_SAMPLES=160_000
MAX_STRING=4096
MAX_FRAMES=2048
MAX_FRAME_BYTES=1 << 20
MAX_METADATA=1 << 20
MAX_SECONDS=35.0
ODE='nav_msgs/msg/Odometry'
POSE='geometry_msgs/msg/PoseStamped'
COV='geometry_msgs/msg/PoseWithCovarianceStamped'
POSE_FIELDS = ('x', 'y', 'yaw')
TWIST_FIELDS = ('vx', 'vy', 'wz', 'speed')
SCALARS = {'Float32': 'f', 'Float64': 'd', 'Int32': 'i', 'Bool': 'B'}
DIAGNOSTIC_FIELDS = ('progress_m', 'e_y_m', 'e_psi_rad', 'u_mps', 'target_u_mps',
                     'solve_us', 'publication_gate_elapsed_ms', 'end_to_end_control_ms')
SCORES={'/autodrive/roboracer_1/last_lap_time':('std_msgs/msg/Float32','Lap time','s'),
        '/autodrive/roboracer_1/best_lap_time':('std_msgs/msg/Float32','Best lap time','s'),
        '/autodrive/roboracer_1/lap_count':('std_msgs/msg/Int32','Lap count',''),
        '/autodrive/roboracer_1/collision_count':('std_msgs/msg/Int32','Collision count','')}


class BagError(ValueError):
    """Import refused, not a partially trusted result."""


@dataclass(frozen=True)
class Sample:
    ns: int
    xy: tuple[float,float] | None = None
    frame: str = ''
    value: float | int | None = None
    value_frame: str = ''
    fields: tuple[float, ...] = ()
    header_ns: int = 0


@dataclass
class Topic:
    name: str
    type: str
    encoding: str
    label: str
    units: str
    entries: list[Sample] = field(default_factory=list)
    times: list[int] = field(default_factory=list)
    count: int = 0
    decoded: int = 0
    invalid: int = 0
    capped: int = 0
    first_ns: int | None = None
    last_ns: int | None = None
    array_fields: int = 0

    @cached_property
    def decoder(self) -> str | None:
        if self.encoding != 'cdr':
            return None
        if self.type in (ODE, POSE, COV):
            return self.type.rsplit('/', 1)[-1]
        if self.type.startswith('std_msgs/msg/'):
            kind = self.type.removeprefix('std_msgs/msg/')
            if kind in SCALARS or kind == 'Float64MultiArray':
                return kind
            if kind == 'String' and self.name == '/mpc/diagnostics':
                return 'JSON'

    def before(self, ns):
        """Actual recorded sample at or before cursor, not interpolated truth."""
        i=bisect.bisect_right(self.times,ns)-1
        return self.entries[i] if i>=0 else None


@dataclass
class Recording:
    paths: tuple[str,...]
    kind: str
    topics: dict
    start_ns: int
    end_ns: int
    count: int
    notes: tuple[str,...]


class Budget:
    def __init__(self,cancel):
        self.deadline=time.monotonic()+MAX_SECONDS
        self.cancel=cancel or (lambda:False)
        self.count=self.expanded=self.records=self.samples=self.input_bytes=0
        self.frame_bytes=0
        self.frames={'':''}

    def check(self):
        if self.cancel(): raise BagError('Import cancelled.')
        if time.monotonic()>self.deadline: raise BagError('Import time limit reached; choose a smaller bag.')

    def record(self):
        self.records+=1
        if self.records>MAX_RECORDS: raise BagError('Too many bag records.')
        if not self.records%256: self.check()


    def input_file(self,n):
        self.input_bytes+=n
        if self.input_bytes>MAX_FILE: raise BagError('Combined parts exceed the import size limit.')

    def bind_frames(self,sample):
        # Per-import canonical references only. No process-global sys.intern.
        unique=set((sample.frame,sample.value_frame))-self.frames.keys()
        cost=sum(sys.getsizeof(v) for v in unique)
        if len(self.frames)+len(unique)>MAX_FRAMES or self.frame_bytes+cost>MAX_FRAME_BYTES:
            return None
        self.frames.update((v,v) for v in unique)
        self.frame_bytes+=cost
        return replace(sample,frame=self.frames[sample.frame],value_frame=self.frames[sample.value_frame])


class Bytes:
    def __init__(self,value,byte='<'):
        self.data=memoryview(value); self.i=0; self.byte=byte

    def get(self,n):
        if not 0<=n<=len(self.data)-self.i: raise BagError('Truncated or inconsistent record.')
        i=self.i; self.i+=n
        return self.data[i:self.i]

    def align(self,n):
        self.get((-self.i)%n)

    def number(self,fmt):
        return struct.unpack(self.byte+fmt,self.get(struct.calcsize(self.byte+fmt)))

    def string(self, *, cdr=False):
        n,=self.number('I')
        if n>MAX_STRING: raise BagError('Oversized topic or frame field.')
        raw=self.get(n).tobytes()
        if cdr:
            if not raw or raw[-1]!=0 or b'\0' in raw[:-1]: raise BagError('Invalid CDR string.')
            raw=raw[:-1]
        try:
            text=raw.decode('utf-8')
            if cdr and not all(v.isprintable() for v in text): raise BagError('Invalid ROS frame ID.')
            return text
        except UnicodeDecodeError as exc: raise BagError('Invalid topic or frame encoding.') from exc


def capabilities(topic, kind, encoding):
    if encoding!='cdr': return '', ''
    if kind==ODE: return 'Planar twist magnitude','m/s'
    expected=SCORES.get(topic)
    if expected and kind==expected[0]: return expected[1:]
    return '', ''


def fields_for(topic: Topic) -> tuple[str, ...]:
    kind = topic.decoder
    if topic.type in (ODE, POSE, COV) and kind:
        return POSE_FIELDS + (TWIST_FIELDS if topic.type == ODE else ())
    if kind == 'Float64MultiArray':
        return tuple(f'data[{i}]' for i in range(topic.array_fields))
    if kind == 'JSON':
        return DIAGNOSTIC_FIELDS
    return ('data',) if kind else ()


def decode(topic: Topic, payload: memoryview, ns: int) -> Sample:
    kind = topic.decoder
    if len(payload) < 4 or len(payload) > (MAX_STRING + 8 if kind != 'JSON' else 64 * 1024):
        raise BagError('Unsupported CDR payload size.')
    mode = int.from_bytes(payload[:2], 'big')
    if mode not in (0, 1):
        raise BagError('Only CDR1 big/little endian encodings are supported.')
    reader = Bytes(payload[4:], '<' if mode else '>')
    if topic.type in (ODE, POSE, COV):
        sec, nano = reader.number('iI')
        if not 0 <= nano < 1_000_000_000:
            raise BagError('Invalid ROS timestamp fields.')
        frame = reader.string(cdr=True)
        child = ''
        if topic.type == ODE:
            reader.align(4)
            child = reader.string(cdr=True)
        reader.align(8)
        x, y, _, qx, qy, qz, qw = reader.number('7d')
        norm = math.hypot(qx, qy, qz, qw)
        yaw = math.nan
        if 0 < norm < math.inf:
            qx, qy, qz, qw = (v / norm for v in (qx, qy, qz, qw))
            yaw = math.atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz))
        if topic.type in (ODE, COV):
            reader.get(36*8)
        value = None
        values = (x, y, yaw) if frame else (math.nan,) * 3
        if topic.type == ODE:
            vx, vy, _, _, _, wz = reader.number('6d')
            reader.get(36*8)
            speed = math.hypot(vx, vy)
            if child and math.isfinite(speed):
                value = speed
            values += (vx, vy, wz, speed) if child else (math.nan,) * 4
        xy = (x, y) if frame and math.isfinite(x) and math.isfinite(y) else None
        if xy is None and value is None:
            raise BagError('No valid framed pose or speed in standard payload.')
        sample = Sample(ns, xy, frame, value, child, values, sec * 1_000_000_000 + nano)
    elif kind == 'Float64MultiArray':
        dimensions, = reader.number('I')
        if dimensions > 16:
            raise BagError('Too many array dimensions.')
        for _ in range(dimensions):
            reader.align(4)
            reader.string(cdr=True)
            reader.align(4)
            reader.number('II')
        reader.align(4)
        _, length = reader.number('II')  # data_offset, sequence length
        if length > MAX_ARRAY_FIELDS:
            raise BagError('Too many numeric array fields.')
        if length:
            reader.align(8)
        values = reader.number(f'{length}d')
        sample = Sample(ns, fields=values)
    elif kind == 'JSON':
        length, = reader.number('I')
        raw = reader.get(length).tobytes()
        try:
            if not raw or raw[-1] != 0:
                raise ValueError('Missing CDR string terminator.')
            obj = json.loads(raw[:-1])
            state = obj.get('state')
            state = state if isinstance(state, list) else []
            reference = obj.get('reference')
            target = reference.get('speed_reference_mps') if isinstance(reference, dict) else None
            values = (obj.get('progress_m'), *(state + [None] * 3)[:3], target,
                      *(obj.get(key) for key in DIAGNOSTIC_FIELDS[-3:]))
            values = tuple(float(v) if type(v) in (float, int) else math.nan for v in values)
        except (ValueError, AttributeError, RecursionError, OverflowError) as exc:
            raise BagError('Invalid diagnostic JSON payload.') from exc
        sample = Sample(ns, fields=values)
    else:
        value, = reader.number(SCALARS[kind])
        scoring = SCORES.get(topic.name)
        if (not math.isfinite(value) or scoring and scoring[0] == topic.type and value < 0
                or kind == 'Bool' and value not in (0, 1)):
            raise BagError('Invalid scalar value.')
        sample = Sample(ns, value=value, fields=(value,))
    if len(reader.data) - reader.i > 3:
        raise BagError('Payload does not match the declared standard ROS message.')
    return sample


@contextmanager
def local_file(path,limit=MAX_FILE):
    if path.resolve(strict=True)!=path.absolute(): raise BagError('Bag paths cannot traverse symlinks.')
    fd=os.open(path,os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f:
        start=os.fstat(f.fileno())
        if not stat.S_ISREG(start.st_mode) or not 0<start.st_size<=limit:
            raise BagError('Select a nonempty regular file within the import size limit.')
        yield f,start
        end=os.fstat(f.fileno())
        if (start.st_size,start.st_mtime_ns,start.st_ctime_ns)!=(end.st_size,end.st_mtime_ns,end.st_ctime_ns):
            raise BagError('Bag changed while reading. Import a finalized copy.')


def bag_layout(path: Path) -> tuple[tuple[Path, ...], dict]:
    """A ROS2 directory may contain only one supported storage format."""
    path=Path(os.path.abspath(path))
    if path.resolve(strict=True)!=path or path.is_symlink(): raise BagError('Choose a non-symlinked local bag.')
    if path.is_file():
        if path.suffix not in ('.mcap','.db3'): raise BagError('Choose an .mcap, .db3 or a ROS2 bag directory.')
        return (path,), {}
    if not path.is_dir(): raise BagError('Choose a regular file or a ROS2 bag directory.')
    files=[]
    for i,leaf in enumerate(path.iterdir()):
        if i>=MAX_TOPICS: raise BagError('Bag directory has too many entries.')
        if leaf.suffix in ('.mcap','.db3'):
            if leaf.is_symlink() or not leaf.is_file(): raise BagError('Bag part is not a plain file.')
            files.append(leaf)
    if not 1<=len(files)<=MAX_PARTS or len({p.suffix for p in files})!=1:
        raise BagError('Directory must contain 1–16 .mcap or .db3 parts of the same kind.')
    if sum(f.stat().st_size for f in files)>MAX_FILE:
        raise BagError('Combined parts exceed the import size limit.')
    meta=path/'metadata.yaml'
    if meta.exists() or meta.is_symlink():
        info = bag_metadata(meta)
        parts=info.get('relative_file_paths')
        storage=info.get('storage_identifier')
        if type(storage)!=str: raise BagError('ROS 2 metadata storage_identifier must be a string.')
        suffix={'mcap':'.mcap','sqlite3':'.db3'}.get(storage)
        if (not suffix or not isinstance(parts,list) or not 1<=len(parts)<=MAX_PARTS
                or any(type(v)!=str or Path(v).name!=v or not v.endswith(suffix) for v in parts)
                or len(set(parts))!=len(parts)):
            raise BagError('Unsupported storage or paths in ROS 2 bag metadata.')
        actual={f.name:f for f in files}
        if any(part not in actual for part in parts): raise BagError('A bag part declared by metadata is missing.')
        return tuple(actual[part] for part in parts), info
    return tuple(sorted(files)), {}


def declared_paths(path: Path) -> tuple[Path, ...]:
    return bag_layout(path)[0]


def bag_metadata(meta: Path) -> dict:
    """Read bounded, plain rosbag2 metadata without following bag paths."""
    with local_file(meta, MAX_METADATA) as (stream, _):
        raw = stream.read(MAX_METADATA + 1)
    try:
        level = 0
        for i, event in enumerate(yaml.parse(raw)):
            if i >= 100_000 or getattr(event, 'anchor', None) is not None:
                raise BagError('Unsupported ROS 2 bag metadata structure.')
            if isinstance(event, (yaml.events.SequenceStartEvent, yaml.events.MappingStartEvent)):
                level += 1
            if isinstance(event, (yaml.events.SequenceEndEvent, yaml.events.MappingEndEvent)):
                level -= 1
            if level > 20:
                raise BagError('ROS 2 metadata nesting exceeds import limit.')
        obj = yaml.safe_load(raw)
        info = obj.get('rosbag2_bagfile_information') if isinstance(obj, dict) else None
        if not isinstance(info, dict):
            raise BagError('Unrecognized ROS 2 bag metadata.')
        return info
    except yaml.YAMLError as exc:
        raise BagError('Invalid ROS 2 bag metadata.') from exc


@lru_cache(maxsize=1)
def _zstd():
    try: lib=ctypes.CDLL('libzstd.so.1')
    except OSError as exc: raise BagError('This MCAP uses Zstandard. Install libzstd1, or export an uncompressed offline copy.') from exc
    p=ctypes.c_void_p; n=ctypes.c_size_t
    lib.ZSTD_findFrameCompressedSize.argtypes=(p,n); lib.ZSTD_findFrameCompressedSize.restype=n
    lib.ZSTD_decompress.argtypes=(p,n,p,n); lib.ZSTD_decompress.restype=n
    lib.ZSTD_isError.argtypes=(n,); lib.ZSTD_isError.restype=ctypes.c_uint
    return lib


def expand_zstd(compressed,size):
    # The output buffer is bounded before any decompression by the caller.
    # Single-frame requirement avoids trailing data and concatenated-frame ambiguity.
    lib=_zstd()
    raw=compressed.tobytes()
    one=lib.ZSTD_findFrameCompressedSize(raw,len(raw))
    if lib.ZSTD_isError(one) or one!=len(raw): raise BagError('Malformed or multi-frame Zstandard chunk.')
    into=ctypes.create_string_buffer(size)
    result=lib.ZSTD_decompress(into,size,raw,len(raw))
    if lib.ZSTD_isError(result) or result!=size: raise BagError('Zstandard chunk does not match its declared size.')
    return into.raw


def bounded_records(f, end, budget):
    while f.tell()<end:
        budget.record()
        if end-f.tell()<9: raise BagError('Truncated MCAP record header.')
        code,n=struct.unpack('<BQ',f.read(9))
        if not code or n>MAX_RECORD or n>end-f.tell(): raise BagError('Unsupported or truncated MCAP record.')
        if code not in (1,2,3,4,5,6,15):
            f.seek(n,os.SEEK_CUR)
            continue
        data=f.read(n)
        if len(data)!=n: raise BagError('MCAP changed or ended mid-record.')
        yield code,data


def crc_range(stream,begin,end,budget):
    stream.seek(begin)
    crc=0
    left=end-begin
    while left:
        budget.check()
        data=stream.read(min(left,1 << 20))
        if not data: raise BagError('File ended while checking MCAP checksum.')
        crc=zlib.crc32(data,crc)
        left-=len(data)
    return crc


def read_mcap(path,budget,register,message):
    schemas={}; channels={}
    with local_file(path) as (f,st):
        budget.input_file(st.st_size)
        if st.st_size<8+9+29+8 or f.read(8)!=MAGIC:
            raise BagError('Invalid MCAP magic.')
        f.seek(-8, os.SEEK_END)
        if f.read(8)!=MAGIC: raise BagError('MCAP is not finalized or missing its footer.')
        f.seek(8); stream=bounded_records(f,st.st_size-8,budget)
        code,head=next(stream,(None,None))
        if code!=1: raise BagError('MCAP is missing its header.')
        h=Bytes(head); h.string(); h.string()
        data_crc=None
        for code,data in stream:
            if code==15:
                if len(data)!=4: raise BagError('Invalid MCAP data-end record.')
                data_crc,=struct.unpack('<I',data)
                break
            if code in (1,2): raise BagError('MCAP data section ended unexpectedly.')
            if code==6:
                chunk=Bytes(data)
                a,b,size,crc=chunk.number('QQQI')
                if b<a or size>MAX_RECORD: raise BagError('Oversized or invalid MCAP chunk.')
                budget.expanded+=size
                if budget.expanded>MAX_EXPANDED: raise BagError('Expanded MCAP exceeds import limit.')
                compression=chunk.string(); n,=chunk.number('Q')
                buffer=chunk.get(n)
                if chunk.i!=len(chunk.data): raise BagError('Invalid MCAP chunk length.')
                if compression=='zstd': buffer=expand_zstd(buffer,size)
                elif compression: raise BagError(f'Unsupported MCAP compression: {compression[:40]}. Use Zstandard or uncompressed.')
                if len(buffer)!=size or (crc and zlib.crc32(buffer)!=crc): raise BagError('MCAP chunk size or checksum does not match.')
                inner=bounded_records(io.BytesIO(buffer),len(buffer),budget)
            else: inner=((code,data),)
            for tag,raw in inner:
                item=Bytes(raw)
                if tag==3:
                    i,=item.number('H')
                    name,schema_encoding=item.string(),item.string()
                    length,=item.number('I')
                    definition=item.get(length)
                    v=(name,schema_encoding,zlib.crc32(definition))
                    if not i or len(schemas)>=MAX_TOPICS and i not in schemas or i in schemas and schemas[i]!=v:
                        raise BagError('Invalid, conflicting or too many MCAP schemas.')
                    schemas[i]=v
                elif tag==4:
                    i,sid=item.number('HH'); name,enc=item.string(),item.string()
                    size,=item.number('I'); item.get(size)
                    if sid and sid not in schemas: raise BagError('MCAP channel has no declared schema.')
                    kind,schema_format,_=schemas.get(sid,('','',0))
                    key=register(name,kind,enc if schema_format in ('ros2msg','ros2idl') else enc+' (schema not decoded)')
                    if len(channels)>=MAX_TOPICS and i not in channels or i in channels and channels[i]!=key:
                        raise BagError('Conflicting or too many MCAP channels.')
                    channels[i]=key
                elif tag==5:
                    cid,_,log,_=item.number('HIQQ')
                    if cid not in channels: raise BagError('MCAP message has no declared channel.')
                    message(channels[cid],log,item.data[item.i:])
                else:
                    # Nested chunk/section control is not a supported MCAP layout.
                    raise BagError('Unexpected MCAP chunk record.')
        if data_crc is None: raise BagError('MCAP data section did not reach a data-end record.')
        data_end=f.tell()
        offset=st.st_size-37; f.seek(offset)
        footer=f.read(29)
        if len(footer)!=29 or struct.unpack_from('<BQ',footer)!=(2,20):
            raise BagError('MCAP is missing its final footer.')
        summary,summary_indexes,summary_crc=struct.unpack_from('<QQI',footer,9)
        if (data_end>offset or bool(summary)!=(data_end<offset)
                or summary not in (0,data_end)
                or summary_indexes and not data_end<=summary_indexes<=offset):
            raise BagError('MCAP footer does not match the data section.')
        if data_crc and data_crc != crc_range(f,0,data_end-13,budget):
            raise BagError('MCAP data section checksum does not match.')
        if summary_crc and summary_crc != crc_range(f,data_end,offset+25,budget):
            raise BagError('MCAP summary checksum does not match.')


def read_sqlite(path,budget,register,message):
    # Only finalized, sidecar-free ROS 2 .db3 recording files.
    for suffix in ('-wal','-shm','-journal'):
        item=Path(str(path)+suffix)
        if item.exists() or item.is_symlink(): raise BagError('Active SQLite sidecars detected. Finalize the recording before import.')
    with local_file(path) as (f,st):
        budget.input_file(st.st_size)
        # Linux descriptor pins the exact inode; URI path is generated from FD,
        # never from bag-provided values. No bag-provided SQL is executed.
        uri=f'file:/proc/self/fd/{f.fileno()}?mode=ro&immutable=1'
        db=sqlite3.connect(uri,uri=True,timeout=0)
        try:
            if hasattr(db,'enable_load_extension'):
                db.enable_load_extension(False)
            if hasattr(db, 'setlimit'):
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_RECORD)
            db.execute('pragma trusted_schema=OFF')
            db.execute('pragma query_only=ON')
            def stop():
                try: budget.check(); return 0
                except BagError: return 1
            db.set_progress_handler(stop,1024)
            # Check ordinary main-database tables *and* mandated stored columns
            # before any potentially hostile schema object is queried for data.
            wanted={'topics':{'id':'INTEGER','name':'TEXT','type':'TEXT','serialization_format':'TEXT'},
                    'messages':{'topic_id':'INTEGER','timestamp':'INTEGER','data':'BLOB'}}
            if sqlite3.sqlite_version_info<(3,37): raise BagError('SQLite 3.37+ is required for safe schema inspection.')
            kinds={name:kind for schema,name,kind,*_ in db.execute('pragma main.table_list')
                   if schema=='main' and name in wanted}
            if kinds!={name:'table' for name in wanted}: raise BagError('SQLite bag needs ordinary ROS 2 topics and messages tables.')
            for table,expected in wanted.items():
                columns={name:(kind.upper(),hidden) for _,name,kind,_,_,_,hidden
                         in db.execute(f'pragma main.table_xinfo({table})')}
                if any(columns.get(name)!=(kind,0) for name,kind in expected.items()):
                    raise BagError(f'SQLite bag {table} is missing required plain ROS 2 columns.')
            channels={}
            for i,name,kind,enc in db.execute('select id,name,type,serialization_format from main.topics limit 513'):
                if len(channels)>=MAX_TOPICS or type(i)!=int or i in channels: raise BagError('Invalid or too many SQLite topics.')
                channels[i]=register(name,kind,enc)
            for cid,ts,data in db.execute(
                    'select topic_id,timestamp,case when length(data)<=? then data end from main.messages',
                    (MAX_RECORD,)):
                budget.record()
                if cid not in channels or not isinstance(data,bytes): raise BagError('Invalid SQLite message row.')
                message(channels[cid],ts,memoryview(data))
        except sqlite3.Error as exc:
            budget.check()
            raise BagError('Cannot read this finalized SQLite ROS 2 bag.') from exc
        finally: db.close()
        if (path.stat().st_dev,path.stat().st_ino)!=(st.st_dev,st.st_ino):
            raise BagError('Bag file has been replaced during import.')


def read_bag(path, cancel=None):
    """Scan selected files once; no messages written, published or deserialized generically."""
    return _read_bag(declared_paths(path), cancel)


def _read_bag(files, cancel, *, selected=None, table_only=False):
    selected_names = {selected} if isinstance(selected, str) else selected
    budget=Budget(cancel); topics={}
    low=high=None
    def register(name,kind,encoding):
        k=(name,kind,encoding)
        if not all(type(v)==str and len(v)<=MAX_STRING and all(ch.isprintable() for ch in v) for v in k):
            raise BagError('Invalid bag topic metadata.')
        if k not in topics and len(topics)>=MAX_TOPICS: raise BagError('Too many distinct bag topics.')
        if k not in topics:
            label,units=capabilities(*k); topics[k]=Topic(*k,label,units)
        return k

    def message(key,ns,data):
        nonlocal low, high
        if type(ns)!=int or not 0<=ns<2**64: raise BagError('Invalid recorder timestamp.')
        if low is None or ns < low:
            low = ns
        if high is None or ns > high:
            high = ns
        topic=topics[key]; topic.count+=1; budget.count+=1
        if budget.count>MAX_MESSAGES: raise BagError('Message limit exceeded; choose a smaller bag.')
        if topic.first_ns is None or ns < topic.first_ns:
            topic.first_ns = ns
        if topic.last_ns is None or ns > topic.last_ns:
            topic.last_ns = ns
        if (selected_names is not None and topic.name not in selected_names) or topic.decoder is None:
            return
        limit = MAX_SERIES_SAMPLES // len(selected_names) if selected_names else 1 if table_only else MAX_SAMPLES
        total = MAX_SERIES_SAMPLES if selected is not None else MAX_BAG_SAMPLES
        scan_array_width = table_only and topic.type == 'std_msgs/msg/Float64MultiArray' and topic.array_fields < MAX_ARRAY_FIELDS
        if not scan_array_width and (len(topic.entries) >= limit or budget.samples >= total):
            topic.capped+=1
            return
        try: sample=decode(topic,data,ns)
        except BagError:
            topic.invalid+=1
            return
        sample=budget.bind_frames(sample)
        if sample is None:
            topic.capped+=1
            return
        if topic.type == "std_msgs/msg/Float64MultiArray":
            topic.array_fields = max(topic.array_fields, len(sample.fields))
        topic.decoded+=1
        if len(topic.entries) < limit and budget.samples < total:
            topic.entries.append(sample); budget.samples+=1

    kind='MCAP' if files[0].suffix.lower()=='.mcap' else 'ROS 2 SQLite3'
    try:
        for part in files:
            budget.check()
            if kind=='MCAP':
                read_mcap(part,budget,register,message)
            else:
                read_sqlite(part,budget,register,message)
    except OSError as exc: raise BagError('Could not read the selected recording.') from exc
    for t in topics.values():
        t.entries.sort(key=lambda s:s.ns); t.times=[v.ns for v in t.entries]
    notes=['Recorder log timestamps, not header timestamps. Latest available samples are displayed without interpolation.',
           'Frames are never merged or transformed. Scoring topics are shown as recorded, not reconstructed lap results.']
    if any(t.capped for t in topics.values()):
        notes.append('Some plots retain only the first bounded sample subset encountered; topic counts and recording duration still include all scanned messages.')
    if any(t.invalid for t in topics.values()):
        notes.append('Some declared standard payloads could not be decoded; see per-topic invalid counts.')
    if not any(t.entries for t in topics.values()): notes.append('No supported CDR telemetry; topic information and recording timeline only.')
    return Recording(tuple(p.name for p in files),kind,topics,low or 0,high or 0,budget.count,tuple(notes))


class Bag:
    """Expose bag metadata and on-demand series. Each series retains up to 200,000 samples.

    File, time, record, message and decompression limits apply to every scan.
    """

    def __init__(self, path: Path):
        self.files = declared_paths(path)
        self.recording = _read_bag(self.files, None, table_only=True)
        self._stamped_comparison = None

    def topic_table(self) -> list[dict]:
        result = []
        for topic in sorted(self.recording.topics.values(), key=lambda item: (item.name, item.type)):
            first, last = topic.first_ns, topic.last_ns
            rate = (topic.count - 1) * 1e9 / (last - first) if first is not None and last > first else None
            result.append(dict(name=topic.name, type=topic.type, count=topic.count,
                               first_ns=first, last_ns=last, rate_hz=rate, decodable=topic.decoder is not None,
                               decoder=topic.decoder, fields=list(fields_for(topic))))
        return result

    def _series(self, name: str, *, pose: bool) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
        import numpy as np

        declared = [t for t in self.recording.topics.values()
                    if t.name == name and t.decoder is not None and (t.type in (ODE, POSE, COV)) == pose]
        if len(declared) != 1:
            raise BagError('Topic is unavailable or has ambiguous message types.')
        if not declared[0].count:
            return np.empty(0, dtype=np.int64), {key: np.empty(0) for key in fields_for(declared[0])}, ''
        topics = _read_bag(self.files, None, selected=name).topics
        topic = topics[(name, declared[0].type, declared[0].encoding)]
        max_ns = np.iinfo(np.int64).max
        samples = [v for v in topic.entries if v.ns <= max_ns
                   and (not pose or v.xy is not None)]
        frame = samples[0].frame if pose and samples else ''
        samples = [v for v in samples if v.frame == frame]
        times = np.fromiter((v.ns for v in samples), dtype=np.int64, count=len(samples))
        values = {key: np.fromiter((v.fields[i] if i < len(v.fields) else math.nan for v in samples),
                                   dtype=np.float64, count=len(samples))
                  for i, key in enumerate(fields_for(topic))}
        return times, values, frame

    def stamped_poses(self, names: tuple[str, ...]) -> dict[str, dict]:
        """Read the selected pose topics once, keeping both timestamp domains."""
        import numpy as np

        selected = frozenset(names)
        if not selected:
            return {}
        if self._stamped_comparison and self._stamped_comparison[0] == selected:
            return self._stamped_comparison[1]
        topics = _read_bag(self.files, None, selected=selected).topics
        result, ambiguous = {}, set()
        for topic in topics.values():
            if topic.name not in selected or topic.decoder is None or topic.type not in (ODE, POSE, COV):
                continue
            if topic.name in result:
                ambiguous.add(topic.name)
                continue
            samples = [v for v in topic.entries if v.xy is not None and v.ns < 2**63]
            frames = {v.frame for v in samples}
            def array(values, dtype):
                return np.fromiter(values, dtype=dtype, count=len(samples))
            result[topic.name] = dict(frame=next(iter(frames)) if len(frames) == 1 else None,
                                      stamps=array((v.header_ns for v in samples), np.int64),
                                      recorder_ns=array((v.ns for v in samples), np.int64),
                                      x=array((v.xy[0] for v in samples), np.float64),
                                      y=array((v.xy[1] for v in samples), np.float64),
                                      yaw=array((v.fields[2] for v in samples), np.float64),
                                      limited=bool(topic.capped or topic.invalid or len(samples) < len(topic.entries)))
        result = {name: pose for name, pose in result.items() if name not in ambiguous}
        self._stamped_comparison = selected, result
        return result

    def scalar_series(self, topic: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        times, fields, _ = self._series(topic, pose=False)
        return times, fields

    def pose_series(self, topic: str) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
        return self._series(topic, pose=True)
