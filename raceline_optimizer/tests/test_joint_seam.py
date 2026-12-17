import numpy as np
import pytest
from optimizer_joint_seam import _rotate_candidate, _priority_ticks


def test_rotate_preserves_clock_and_unwraps_cyclic_yaw():
    q=np.zeros((3,23));q[:,2]=[0.,-2.,-4.];q[:,22]=.5
    x,t=_rotate_candidate(q,(6,7,9),1,-1)
    assert t==(7,9,6)
    assert x[:,2]==pytest.approx([-2.,-4.,-2*np.pi])
    assert np.array_equal(x[:,22],[.5,.5,.5])
    assert q[:,2].tolist()==[0.,-2.,-4.]


def test_dense_repair_picks_multiple_tight_regions():
    c=np.full(25,.07);c[[2,4,19]]=[.049,.0495,.05]
    assert _priority_ticks(c)==[2,19]


def test_joint_repair_only_proposes_after_natural_near_closure_stall():
    from optimizer_literal_cold import joint_repair_eligible
    info=dict(last_defect=4.5e-5,solver='bounded local stall')
    assert joint_repair_eligible(info,30.)
    assert not joint_repair_eligible(info,5.)
    assert not joint_repair_eligible(dict(info,solver='proof reserve'),30.)
    assert not joint_repair_eligible(dict(info,last_defect=1.e-3),30.)
    assert not joint_repair_eligible(dict(info,last_defect=9.e-6),30.)


def test_rotate_rejects_bad_hold_count_and_handles_other_winding():
    q=np.zeros((4,23))
    q[:,2]=[0.,1.,2.,3.]
    with pytest.raises(ValueError):
        _rotate_candidate(q,(6,7,9),1,1)
    x,t=_rotate_candidate(q,(6,7,9,10),2,1)
    assert t==(9,10,6,7)
    assert x[:,2]==pytest.approx([2.,3.,2*np.pi,1+2*np.pi])
