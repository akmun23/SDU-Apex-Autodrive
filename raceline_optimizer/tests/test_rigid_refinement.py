import numpy as np
import optimizer_margin_search as margin


def test_between_grid_pose_gain_and_soft_budget(monkeypatch):
    trace=np.zeros((2,21))
    trace[1,0]=1.
    pivot=trace[:,:2].mean(axis=0)
    monkeypatch.setattr(margin,'ordered_crossings',lambda *args: ())
    def wall(x,yaw):
        sign=np.where(x[:,0]<.5,1.,-1.)
        return .055+np.where(sign>0,0.,.00031)+sign*(x[:,0]-(sign<0))
    c=wall(trace[:,:2],trace[:,2])
    v,best=margin._refine_pose(trace,wall,(),pivot,np.zeros(3),c,lambda:None,lambda:1.)
    assert np.isclose(v[0],.000155,atol=1.e-7)
    assert np.isclose(best,.055155,atol=1.e-7)
    kept,score=margin._refine_pose(trace,wall,(),pivot,v,
        wall(margin._transform(trace,v,pivot)[:,:2],trace[:,2]),lambda:None,lambda:0.)
    assert np.array_equal(kept,v)
    assert np.isclose(score,best)


def test_refinement_does_not_swallow_hard_timeout():
    import pytest
    trace=np.zeros((2,21))
    def stop():
        raise TimeoutError('global cancellation')
    with pytest.raises(TimeoutError,match='global cancellation'):
        margin._refine_pose(trace,lambda *a:None,(),np.zeros(2),np.zeros(3),
                            np.ones(2),stop,lambda:0.)
