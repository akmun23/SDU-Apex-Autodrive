"""Small independently authored serialization fixtures, no ROS or solver."""
import ctypes
import os
from pathlib import Path
import sqlite3
import struct
import zlib

import pytest

from apex_studio import bags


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


def test_limited_candidate_has_correct_count_and_notes(tmp_path,monkeypatch):
    p=tmp_path/'bounded.mcap'; make_bag(p)
    monkeypatch.setattr(bags,'MAX_SAMPLES',1)
    bag=bags.read_bag(p); t=next(iter(bag.topics.values()))
    assert t.capped==2 and len(t.entries)==1 and t.count==3 and bag.end_ns-bag.start_ns==2_000_000_001
    assert any('subset' in note for note in bag.notes)
    with pytest.raises(bags.BagError,match='cancelled'): bags.read_bag(p,lambda:True)


def test_unknown_encoding_and_invalid_standard_data_are_listed(tmp_path):
    p=tmp_path/'metadata.mcap'
    p.write_bytes(mcap(packed('nav_msgs/msg/Odometry','/plain','protobuf')+samples()))
    t=next(iter(bags.read_bag(p).topics.values()))
    assert t.decoded==t.invalid==t.capped==0 and t.unsupported==t.count==3
    p.write_bytes(mcap(packed('nav_msgs/msg/Odometry','/plain')+
        record(5,struct.pack('<HIQQ',1,1,1,1)+b'off')))
    t=next(iter(bags.read_bag(p).topics.values()))
    assert not t.entries and t.invalid==1 and t.unsupported==t.capped==0 and t.count==1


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


def data_with_crcs(contents,summary_kind):
    # Construct CRC fields independently from offsets in the MCAP spec.
    section=bags.MAGIC+record(1,u32('ros2')+u32('fixture'))+contents
    data_end=record(15,struct.pack('<I',zlib.crc32(section)))
    summary=record(12,u32('present')+u32(b'')) if summary_kind=='summary' else b''
    after_data=len(section)+len(data_end)
    offset=after_data+len(summary)
    footer_body=struct.pack('<QQ',after_data if summary else 0,offset if summary_kind=='empty_indexes' else 0)
    footer_prefix=struct.pack('<BQ',2,20)+footer_body
    footer=footer_prefix+struct.pack('<I',zlib.crc32(summary+footer_prefix))
    return section+data_end+summary+footer+bags.MAGIC,after_data


@pytest.mark.parametrize('kind',['summary','no_summary','empty_indexes'])
def test_whole_data_and_summary_checksum(tmp_path,kind):
    p=tmp_path/'crc.mcap'
    contents=packed('nav_msgs/msg/Odometry','/test_odom')+samples()
    data,data_end=data_with_crcs(contents,kind)
    p.write_bytes(data); assert bags.read_bag(p).count==3
    corrupt=bytearray(data); corrupt[17+4]^=1
    p.write_bytes(corrupt)
    with pytest.raises(bags.BagError,match='data section checksum'): bags.read_bag(p)
    corrupt=bytearray(data); corrupt[-9]^=1
    p.write_bytes(corrupt)
    with pytest.raises(bags.BagError,match='summary checksum'): bags.read_bag(p)


@pytest.mark.parametrize('bad_table,error',[
    ('create virtual table messages using fts5(topic_id,timestamp,data)','ordinary'),
    ("create view messages as select 1 as topic_id, 0 as timestamp, x'' as data",'ordinary'),
    ('create table messages(topic_id integer,timestamp integer,data blob generated always as (zeroblob(4)) stored)','plain'),
    ('create table messages(topic_id integer,timestamp integer,wrong blob)','plain'),
])
def test_sqlite_schema_inspection_precedes_payload_query(tmp_path,bad_table,error):
    p=tmp_path/'hostile.db3'
    with sqlite3.connect(p) as db:
        db.execute('create table topics(id integer primary key,name text,type text,serialization_format text)')
        try: db.execute(bad_table)
        except sqlite3.OperationalError as exc:
            if 'no such module: fts5' in str(exc): pytest.skip('underlying SQLite lacks FTS5')
            raise
    before=p.read_bytes()
    with pytest.raises(bags.BagError,match=error): bags.read_bag(p)
    assert p.read_bytes()==before


def test_frame_interning_and_capped_memory_are_per_import(tmp_path,monkeypatch):
    p=tmp_path/'frames.mcap'
    result=[]
    for i,frame in enumerate(('valid','valid','new')):
        result.append(record(5,struct.pack('<HIQQ',1,i,i,i)+odom(i,-i,3,4,frame=frame,child='body')))
    p.write_bytes(mcap(packed('nav_msgs/msg/Odometry','/odom')+b''.join(result)))
    monkeypatch.setattr(bags,'MAX_FRAMES',3)  # empty, valid and body
    bag=bags.read_bag(p); t=next(iter(bag.topics.values()))
    assert t.count==3==t.decoded+t.invalid+t.unsupported+t.capped
    assert t.decoded==2 and t.capped==1
    assert t.entries[0].frame is t.entries[1].frame
    assert t.entries[0].value_frame is t.entries[1].value_frame
    monkeypatch.setattr(bags,'MAX_FRAME_BYTES',128)
    oversized=record(5,struct.pack('<HIQQ',1,0,0,0)+odom(0,0,3,4,frame='x'*300,child='body'))
    p.write_bytes(mcap(packed('nav_msgs/msg/Odometry','/odom')+oversized))
    t=next(iter(bags.read_bag(p).topics.values()))
    assert t.count==1==t.capped and t.decoded==0


def test_storage_identifier_must_be_scalar_text(tmp_path):
    make_bag(tmp_path/'run_0.mcap')
    metadata=tmp_path/'metadata.yaml'
    metadata.write_text('rosbag2_bagfile_information:\n  storage_identifier: [mcap]\n  relative_file_paths: [run_0.mcap]\n')
    with pytest.raises(bags.BagError,match='storage_identifier must be a string'):
        bags.read_bag(tmp_path)


def test_extreme_finite_cdr_and_nan_are_classified(tmp_path):
    p=tmp_path/'range.mcap'
    params=[(-1e308,0.,1e308,0.),(1e308,1e307,1e308,0.),(float('nan'),0.,float('nan'),0.)]
    messages=b''.join(record(5,struct.pack('<HIQQ',1,i,i,i)+odom(*params[i])) for i in range(len(params)))
    p.write_bytes(mcap(packed('nav_msgs/msg/Odometry','/odom')+messages))
    t=next(iter(bags.read_bag(p).topics.values()))
    assert t.count==3 and t.decoded==2 and t.invalid==1
    assert t.entries[0].xy==(-1e308,0.) and t.entries[1].value==1e308


def test_bounded_numeric_topic_series(tmp_path, monkeypatch):
    import numpy as np

    path = tmp_path / 'numbers.db3'
    header = b'\0\1\0\0'
    with sqlite3.connect(path) as db:
        db.execute('create table topics(id integer primary key,name text,type text,serialization_format text)')
        db.execute('create table messages(id integer primary key,topic_id integer,timestamp integer,data blob)')
        for topic, kind in enumerate(('Float64', 'Bool', 'Float64MultiArray', 'Float32'), 1):
            db.execute('insert into topics values (?,?,?,?)', (topic, '/' + kind, 'std_msgs/msg/' + kind, 'cdr'))
        for topic, payload in enumerate((
            struct.pack('<d', -2.25), b'\1', struct.pack('<III4x2d', 0, 0, 2, 1.0, -4.5), struct.pack('<f', -0.75),
        ), 1):
            for i in range(5):
                db.execute('insert into messages (topic_id,timestamp,data) values (?,?,?)',
                           (topic, 1_800_000_000_000_000_000 + i * 100_000_000, header + payload))
    monkeypatch.setattr(bags, 'MAX_SAMPLES', 1)
    monkeypatch.setattr(bags, 'MAX_SERIES_SAMPLES', 3)
    bag = bags.Bag(path)
    topics = {topic['name']: topic for topic in bag.topic_table()}
    assert topics['/Float64']['count'] == 5
    assert topics['/Float64']['rate_hz'] == 10
    assert topics['/Float64MultiArray']['fields'] == ['data[0]', 'data[1]']
    times, values = bag.scalar_series('/Float64MultiArray')
    assert times.dtype == np.int64 and len(times) == 3
    assert values['data[1]'].dtype == np.float64 and values['data[1]'].tolist() == [-4.5] * 3
    assert bag.scalar_series('/Bool')[1]['data'].tolist() == [1.] * 3
    assert bag.scalar_series('/Float64')[1]['data'].tolist() == [-2.25] * 3
    assert bag.scalar_series('/Float32')[1]['data'].tolist() == [-0.75] * 3
