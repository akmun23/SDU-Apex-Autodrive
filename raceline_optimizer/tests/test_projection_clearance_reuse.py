from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import optimizer_variable_shooting as shooting


def test_reuses_clearance_only_for_accepted_state():
    z=np.zeros((2,23))
    z[:,0]=2.
    z[:,3]=1.
    z[:,22]=.1
    direction=np.zeros_like(z)
    direction[:,0]=-4.
    model=SimpleNamespace(run=lambda a:a.copy(), tangent=lambda *_:None)
    measured=[]
    def measure(road,y):
        measured.append(y[0,0])
        return np.full(len(y),.061+y[0,0]*.001)

    with patch.object(shooting,'residual',side_effect=lambda z,y,w:y[:,:21].copy()*
                      np.r_[1.,np.zeros(20)]), \
         patch.object(shooting,'clearance',side_effect=measure), \
         patch.object(shooting,'operator'), \
         patch.object(shooting,'wall_rows',return_value=None), \
         patch.object(shooting,'correction',return_value=direction):
        result,info=shooting.projection(z,model,SimpleNamespace(winding=-1),
                                        lambda:None,lambda:False)
    assert measured==[2.,-2.,0.]
    assert info == dict(solver="target local residual", last_defect=0., iterations=2)
    np.testing.assert_array_equal(result[:,0],0.)
