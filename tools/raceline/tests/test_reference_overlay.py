"""Geometry and file-boundary coverage without solver or a real bag."""
from pathlib import Path
import math
import os
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from apex_studio.bags import Sample, Topic
from optimizer_reference_overlay import MAX_BYTES, MAX_POINTS, MAX_SAMPLES, ReferenceError, compare_samples, read_raceline


def square(tmp_path):
    p=tmp_path/'raceline.csv'
    p.write_text('# sdu_apex_source_witness/v1\n# s_m,x_m,y_m,psi_rad\n0,0,0,0\n2,2,0,0\n4,2,2,0\n6,0,2,0\n')
    return read_raceline(p)


def test_current_practice_csv_is_accepted():
    p=HERE.parents[1]/'f1tenth_planning/trajectories/practice/raceline.csv'
    before=p.read_bytes()
    line=read_raceline(p)
    assert line.name=='raceline.csv' and 3<=len(line.start)<=MAX_POINTS
    assert line.closest(tuple(line.start[0]))[0]==0.
    assert p.read_bytes()==before


def test_segment_projection_and_explicit_last_to_first(tmp_path):
    line=square(tmp_path)
    for xy, distance, nearest in [
        ((1.,-.5),.5,(1.,0.)),((-.5,1.),.5,(0.,1.)),((3.,3.),math.sqrt(2),(2.,2.))]:
        got,pt=line.closest(xy)
        assert got==pytest.approx(distance) and pt==pytest.approx(nearest)
    assert line.closest((1e308,0)) is None and line.closest((math.nan,0)) is None


def test_frame_time_and_cap_semantics(tmp_path):
    line=square(tmp_path)
    samples=[Sample(0,(0.,0.),'map'),Sample(1,(1.,-99.),'map'),
             Sample(1,(2.,-50.),'odom'),Sample(2,(1.,-.5),'map'),Sample(3,(0.,-2.),'map'),
             Sample(4,(1e308,0.),'map')]
    topic=Topic('/odom','nav_msgs/msg/Odometry','cdr','Speed','m/s',samples)
    out=compare_samples(line,topic,'map')
    assert (out.used,out.in_frame,out.outside_bound,out.hidden_at_same_time)==(3,5,1,1)
    assert out.rms_m==pytest.approx(math.sqrt(4.25/3)) and out.p95_m==out.max_m==2 and out.worst_ns==3
    assert compare_samples(line,topic,'unseen').worst_ns is None
    samples[:]=[Sample(i,(1.,-float(i)),'map') for i in range(2*MAX_SAMPLES)]
    decimated=compare_samples(line,topic,'map')
    assert decimated.used==MAX_SAMPLES and decimated.in_frame==2*MAX_SAMPLES
    assert decimated.worst_ns==2*MAX_SAMPLES-1
    with pytest.raises(ReferenceError,match='cancelled'):
        compare_samples(line,topic,'map',lambda:True)


@pytest.mark.parametrize('bad', [
    b'x,y\n0,0\n1,2',
    b's_m,x_m,y_m\n1,0,0\n1,1,0\n2,0,1',
    b's_m,x_m,y_m\n0,0,nan\n1,1,0\n2,0,1',
    b's_m,x_m,y_m\n0,0,0\n1,0,0\n2,0,0',
    b's_m,x_m,y_m\n0,0,inf\n1,1,0\n2,0,1',
    b's_m,x_m,y_m\n0,0,0,2\n1,1,0\n2,0,1',
    b's_m,x_m,y_m\n0,'+b'3'*4096+b',1',
    b'\xff'
])
def test_bad_csv_rejected(tmp_path,bad):
    f=tmp_path/'bad.csv'; f.write_bytes(bad)
    with pytest.raises(ReferenceError):
        read_raceline(f)


def test_file_and_row_limits(tmp_path):
    p=tmp_path/'huge.csv'
    with p.open('wb') as f: f.truncate(MAX_BYTES+1)
    with pytest.raises(ReferenceError,match='4 MiB'): read_raceline(p)
    p.write_text('s_m,x_m,y_m\n'+''.join(f'{i},1,2\n' for i in range(MAX_POINTS+1)))
    with pytest.raises(ReferenceError,match='point limit'): read_raceline(p)
    link=tmp_path/'symlink.csv'; link.symlink_to(p)
    with pytest.raises(ReferenceError,match='non-symlinked'): read_raceline(link)
    fifo=tmp_path/'fifo.csv'; os.mkfifo(fifo)
    with pytest.raises(ReferenceError,match='non-symlinked'): read_raceline(fifo)
