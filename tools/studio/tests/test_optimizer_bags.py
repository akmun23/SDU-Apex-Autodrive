"""Small independently authored serialization fixtures, no ROS or solver."""
import ctypes
import math
from pathlib import Path
import sqlite3
import struct
import sys
import zlib

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import optimizer_bags as bags
from optimizer_reference_overlay import read_raceline


def u32(s):
    if isinstance(s,str): s=s.encode()
    return struct.pack('<I',len(s))+s


def record(code,raw):
    return struct.pack('<BQ',code,len(raw))+raw


def odom(x,y,vx,vy,frame='map',child='base_link',end='<'):
    payload=bytearray(struct.pack(end+'iI',17,320))
    def cdr_text(text):
        payload.extend(b'\0' * (-len(payload)%4))
        text=text.encode()+b'\0'
        payload.extend(struct.pack(end+'I',len(text))+text)
    cdr_text(frame); cdr_text(child)
    payload.extend(b'\0' * (-len(payload)%8))
    # ROS nav_msgs/Odometry: header, child id, pose + cov, twist + cov.
    payload.extend(struct.pack(end+'85d',x,y,0,0,0,0,1,*[0]*36,vx,vy,0,0,0,0,*[0]*36))
    return (b'\0\1\0\0' if end=='<' else b'\0'*4)+payload


def packed(kind,topic,encoding='cdr'):
    return (record(3,struct.pack('<H',1)+u32(kind)+u32('ros2msg')+u32('fixture definition'))
       + record(4,struct.pack('<HH',1,1)+u32(topic)+u32(encoding)+u32(b'')))


def samples():
    start=1_800_000_000_000_000_000
    out=[]
    for i,ns in enumerate((start+2_000_000_001,start,start+1_000_000_000)):
        out.append(record(5,struct.pack('<HIQQ',1,i,ns,ns)+odom(i,-i,3,4,frame='other' if i==2 else 'map',end='>' if i==2 else '<')))
    return b''.join(out)


def mcap(contents):
    return (bags.MAGIC+record(1,u32('ros2')+u32('fixture'))+contents+
            record(15,b'\0'*4)+record(2,b'\0'*20)+bags.MAGIC)


def compress(raw):
    try: lib=ctypes.CDLL('libzstd.so.1')
    except OSError: pytest.skip('libzstd unavailable; bounded uncompressed tests still run')
    p,n=ctypes.c_void_p,ctypes.c_size_t
    lib.ZSTD_compressBound.argtypes=(n,); lib.ZSTD_compressBound.restype=n
    lib.ZSTD_compress.argtypes=(p,n,p,n,ctypes.c_int); lib.ZSTD_compress.restype=n
    into=ctypes.create_string_buffer(lib.ZSTD_compressBound(len(raw)))
    i=lib.ZSTD_compress(into,len(into),raw,len(raw),1)
    return into.raw[:i]


def chunk(inner,coding=''):
    data=compress(inner) if coding else inner
    return record(6,struct.pack('<QQQI',0,1,len(inner),zlib.crc32(inner))+u32(coding)+struct.pack('<Q',len(data))+data)


def make_bag(path,variant='plain'):
    contents=packed('nav_msgs/msg/Odometry','/test_odom')+samples()
    if variant!='plain': contents=chunk(contents, 'zstd' if variant=='zstd' else '')
    path.write_bytes(mcap(contents))


@pytest.mark.parametrize('variant',['plain','chunk','zstd'])
def test_exact_replay_counts_units_and_nanosecond_sort(tmp_path,variant):
    recording=tmp_path/'recording'; recording.mkdir()
    f=recording/'original.mcap'; make_bag(f,variant)
    before=f.read_bytes(); out=bags.read_bag(recording)
    assert f.read_bytes()==before
    assert out.end_ns-out.start_ns==2_000_000_001 and out.count==3 and out.kind=='MCAP'
    topic=next(iter(out.topics.values()))
    first=topic.before(out.start_ns); final=topic.before(out.end_ns); mid=topic.before(out.start_ns+1_000_000_000)
    assert topic.count==topic.decoded==3 and topic.units=='m/s'
    assert first.xy==(1.,-1.) and first.frame=='map' and first.value==5. and first.value_frame=='base_link'
    assert mid.frame=='other' and mid.xy==(2.,-2.)
    assert final.xy==(0.,0.) and not topic.before(out.start_ns-1)


def test_sqlite_readonly_and_unknown_payload(tmp_path):
    p=tmp_path/'run.db3'
    with sqlite3.connect(p) as db:
        db.execute('create table topics(id integer primary key,name text,type text,serialization_format text)')
        db.execute('create table messages(id integer primary key,topic_id integer,timestamp integer,data blob)')
        for k,r in enumerate([('/world_odom','nav_msgs/msg/Odometry','cdr'),('/unknown','example/msg/Data','cdr'),
                              ('/autodrive/roboracer_1/last_lap_time','std_msgs/msg/Float32','cdr')],1):
            db.execute('insert into topics values (?,?,?,?)',(k,*r))
        for i,payload in enumerate([odom(11,12,6,8),b'opaque',b'\0\1\0\0'+struct.pack('<f',4.75)],1):
            db.execute('insert into messages values (?,?,?,?)',(i,i,5+i,payload))
    before=p.read_bytes()
    bag=bags.read_bag(tmp_path)
    assert p.read_bytes()==before and bag.kind=='ROS 2 SQLite3' and bag.count==3
    assert [t.entries[0].value for t in bag.topics.values() if t.entries]==[10.,4.75]
    (tmp_path/'run.db3-wal').touch()
    with pytest.raises(bags.BagError,match='sidecar'): bags.read_bag(p)


def test_corrupt_chunk_rejected_before_decompression(tmp_path,monkeypatch):
    p=tmp_path/'invalid.mcap'
    p.write_bytes(mcap(record(6,struct.pack('<QQQI',10,20,bags.MAX_RECORD+1,0)+u32('zstd')+struct.pack('<Q',0))))
    monkeypatch.setattr(bags,'expand_zstd',lambda *a:pytest.fail('must not decompress oversized records'))
    with pytest.raises(bags.BagError,match='Oversized'): bags.read_bag(p)
    p.write_bytes(mcap(record(6,struct.pack('<QQQI',10,20,1,1)+u32('')+struct.pack('<Q',1)+b'x')))
    with pytest.raises(bags.BagError,match='checksum'): bags.read_bag(p)
    p.write_bytes(mcap(record(6,struct.pack('<QQQI',10,20,1,1)+u32('lz4')+struct.pack('<Q',1)+b'x')))
    with pytest.raises(bags.BagError,match='Unsupported MCAP compression'): bags.read_bag(p)


def test_ros_metadata_picks_only_declared_parts_and_rejects_traversal(tmp_path):
    make_bag(tmp_path/'run_0.mcap')
    make_bag(tmp_path/'unused_copy.mcap')
    metadata=tmp_path/'metadata.yaml'
    metadata.write_text('rosbag2_bagfile_information:\n  storage_identifier: mcap\n  relative_file_paths: [run_0.mcap]\n')
    assert bags.read_bag(tmp_path).paths==('run_0.mcap',)
    metadata.write_text(metadata.read_text().replace('run_0.mcap','../run_0.mcap'))
    with pytest.raises(bags.BagError,match='paths'): bags.read_bag(tmp_path)
    metadata.write_text('rosbag2_bagfile_information: &a [*a]')
    with pytest.raises(bags.BagError,match='structure'): bags.read_bag(tmp_path)



def square(tmp_path):
    p=tmp_path/'raceline.csv'
    p.write_text('# sdu_apex_source_witness/v1\n# s_m,x_m,y_m,psi_rad\n0,0,0,0\n2,2,0,0\n4,2,2,0\n6,0,2,0\n')
    return read_raceline(p)

def test_segment_projection_and_explicit_last_to_first(tmp_path):
    line=square(tmp_path)
    for xy, distance, nearest in [
        ((1.,-.5),.5,(1.,0.)),((-.5,1.),.5,(0.,1.)),((3.,3.),math.sqrt(2),(2.,2.))]:
        got,pt=line.closest(xy)
        assert got==pytest.approx(distance) and pt==pytest.approx(nearest)
    assert line.closest((1e308,0)) is None and line.closest((math.nan,0)) is None
