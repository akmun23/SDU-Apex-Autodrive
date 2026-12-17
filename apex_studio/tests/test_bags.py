"""Small independently authored serialization fixtures, no ROS or solver."""
import sqlite3
import struct
import zlib

import pytest

from apex_studio.runs import bags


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


def chunk(inner):
    return record(6, struct.pack('<QQQI', 0, 1, len(inner), zlib.crc32(inner))
                  + u32('') + struct.pack('<Q', len(inner)) + inner)


def make_bag(path, *, chunked=False):
    contents=packed('nav_msgs/msg/Odometry','/test_odom')+samples()
    if chunked: contents=chunk(contents)
    path.write_bytes(mcap(contents))


def test_exact_replay_counts_units_and_nanosecond_sort(tmp_path):
    recording=tmp_path/'recording'; recording.mkdir()
    f=recording/'original.mcap'; make_bag(f, chunked=True)
    before=f.read_bytes(); out=bags.read_bag(recording)
    assert f.read_bytes()==before
    assert out.end_ns-out.start_ns==2_000_000_001 and out.count==3 and out.kind=='MCAP'
    topic=next(iter(out.topics.values()))
    first=topic.before(out.start_ns); final=topic.before(out.end_ns); mid=topic.before(out.start_ns+1_000_000_000)
    assert topic.count==topic.decoded==3 and topic.units=='m/s'
    assert first.xy==(1.,-1.) and first.frame=='map' and first.value==5. and first.value_frame=='base_link'
    assert mid.frame=='other' and mid.xy==(2.,-2.)
    assert final.xy==(0.,0.) and not topic.before(out.start_ns-1)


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


@pytest.mark.parametrize('bad_table,error',[
    ("create view messages as select 1 as topic_id, 0 as timestamp, x'' as data",'ordinary'),
    ('create table messages(topic_id integer,timestamp integer,wrong blob)','plain'),
])
def test_sqlite_schema_inspection_precedes_payload_query(tmp_path,bad_table,error):
    p=tmp_path/'hostile.db3'
    with sqlite3.connect(p) as db:
        db.execute('create table topics(id integer primary key,name text,type text,serialization_format text)')
        db.execute(bad_table)
    before=p.read_bytes()
    with pytest.raises(bags.BagError,match=error): bags.read_bag(p)
    assert p.read_bytes()==before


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
    original = path.read_bytes()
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
    assert path.read_bytes() == original

    path.with_name(path.name + '-wal').touch()
    with pytest.raises(bags.BagError, match='sidecar'):
        bags.Bag(path)
    assert path.read_bytes() == original
