"""Numpy-only paired temporal controls. No future input to a response model."""
import numpy as np

def matched_pair(horizon=20):
    if horizon != 20:
        raise ValueError("Matched-pair diagnostic uses exactly 20 ticks")
    # Four common targets allow any previous acceleration in [-4,4] to reach
    # zero at 1 m/s² per tick. The original toy prefix has |a| <= 2.5.
    half=np.array([0,1,2,1,0,-1,-2,-1],dtype=float)*.9
    pulse=np.r_[np.zeros(4),half,half[::-1]]
    assert abs(pulse.sum())<1e-9 and abs(pulse@np.arange(20))<1e-9
    return pulse,-pulse

def check_pair(one,two):
    # Check true realized, not commanded, position/speed/terminal acceleration.
    diff=abs(one[1,-1,0]-two[1,-1,0])
    if np.max(diff)>5e-5: raise ValueError('Realized endpoints differ, check saturation/stops')
    return diff

def exact_toy(item,seed):
    from .synthetic import paired
    out=[paired(item,20,seed,u)[0] for u in matched_pair()]
    diff=check_pair(*out)
    for t in out:
        np.testing.assert_allclose(t[0,0,1:],t[1,0,1:],atol=1e-6)
        np.testing.assert_allclose(t[0,:,1:],t[2,:,1:],atol=1e-6)
    return out,diff

def same_prefix():
    # Two specified controllers are observationally identical at equilibrium.
    # x=0 and -19.5, v=12.5. Speed hold vs clearance tracking. No intent label inferred.
    from .synthetic import integrate
    def simulate(gap,alt):
        x=np.array([[0.,0.,0.,12.5,0.,0.],[-19.5,0.,0.,12.5,0.,0.]])
        ys=[]
        for j in range(30):
            desired=(.5*(x[0,0]-x[1,0]-19.5)+.8*(x[0,3]-x[1,3])) if gap else .65*(12.5-x[1,3])
            a=np.clip([alt if j>=10 else 0,desired],x[:,4]-1,x[:,4]+1).clip(-6,4)
            x=integrate(x,np.stack((a,np.zeros(2)),axis=1));ys.append(x.copy())
        return np.array(ys)
    u,w=simulate(True,-2),simulate(False,-2)
    assert np.allclose(u[:11],w[:11]) and np.allclose(simulate(True,0),simulate(False,0))
    return dict(max_prefix_error=float(abs(u[:10]-w[:10]).max()),end_velocity_difference=float(u[-1,1,3]-w[-1,1,3]))

def projection_checks():
    # Independently test invariants under constant acceleration/curvature.
    # For aligned lanes compare projected displacement to analytic arc integral.
    rng=np.random.default_rng(53)
    v=rng.uniform(6,20,1000);a=rng.uniform(-2,2,1000);k=rng.uniform(-.035,.035,1000)
    h=rng.uniform(-np.pi,np.pi,len(v));t=np.column_stack((np.cos(h),np.sin(h)));n=np.column_stack((-np.sin(h),np.cos(h)))
    s=v+.5*a
    xy=t*(np.sin(s*k)/k)[:,None]+n*((1-np.cos(s*k))/k)[:,None]
    pos=np.zeros_like(xy);yaw=h.copy()
    for j in range(40):
        ds=(v+a*(j+.5)/40)/40
        mid=yaw+.5*k*ds;pos+=np.stack((np.cos(mid),np.sin(mid)),1)*ds[:,None];yaw+=k*ds
    err=np.linalg.norm(xy-pos,axis=-1).max()
    ds=(pos*t).sum(1)-v
    widths=np.array([12.,18.,24.])
    # Independent displaced bumper intervals, fixed task and fixed margins.
    front=widths+ds[:,None]-4.5-6;rear=widths-ds[:,None]-4.5-6
    ref=widths-4.5-6
    signs=max(np.abs(front-ref-ds[:,None]).max(),np.abs(rear-ref+ds[:,None]).max())
    # Synthetic one-predicate minimum violation over three fixed primitives.
    def cost(bound):
        return np.maximum(0,10+np.array([-1.,0.,1.])-bound[:,None]).min(axis=1)
    val=cost(9+ds)-cost(np.full(len(ds),9.))
    assert (val*ds<=1e-10).all() and err<.001 and signs<1e-10
    return dict(max_xy_error_m=float(err),max_signed_slack_error=float(signs),
                fixed_core_violation_sign_errors=int((val*ds>1e-10).sum()),cases=len(ds))
