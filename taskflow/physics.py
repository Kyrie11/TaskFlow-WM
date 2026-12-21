import torch

DT = 0.1
# Passenger-vehicle pilot envelope, not a safety certificate.
AMAX, AMIN, KMAX, JMAX, KRATE = 4., -6., .22, 10., .25

def wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))

def bounds(x, dt=DT):
    a,k = x[...,4], x[...,5]
    return (torch.stack(((a-JMAX*dt).clamp(AMIN,AMAX),(k-KRATE*dt).clamp(-KMAX,KMAX)),-1),
            torch.stack(((a+JMAX*dt).clamp(AMIN,AMAX),(k+KRATE*dt).clamp(-KMAX,KMAX)),-1))

def project(x, u, dt=DT):
    lo,hi = bounds(x,dt)
    return torch.minimum(torch.maximum(u,lo),hi)

def decode(x,z,dt=DT):
    lo,hi=bounds(x,dt)
    return lo+(hi-lo)*(.5+.5*z.tanh())

def inverse_target(x,y,dt=DT):
    vbar=.5*(x[...,3]+y[...,3])
    raw=torch.stack((2*(y[...,3]-x[...,3])/dt-x[...,4],
                     2*wrap(y[...,2]-x[...,2])/(dt*vbar.clamp_min(.5))-x[...,5]),-1)
    # At standstill acceleration/curvature are not identifiable from pose.
    raw=torch.stack((raw[...,0],torch.where(vbar>=1.,raw[...,1],x[...,5])),-1)
    u=project(x,raw,dt)
    lo,hi=bounds(x,dt)
    z=torch.atanh((2*(u-lo)/(hi-lo).clamp_min(1e-6)-1).clamp(-.98,.98))
    return z,u,(raw-u).abs(),vbar>=1.

def step(x,u,dt=DT,substeps=4,return_diagnostics=False):
    u=project(x,u,dt)
    p=x[...,:2]; yaw=x[...,2]; v=x[...,3]
    a0,k0=x[...,4],x[...,5]
    h=dt/substeps
    peak_lat=(v.square()*k0).abs()
    for j in range(substeps):
        f=(j+.5)/substeps
        a=a0+(u[...,0]-a0)*f
        k=k0+(u[...,1]-k0)*f
        vn=(v+h*a).clamp_min(0.)
        vm=.5*(v+vn); dtheta=h*vm*k
        mid=yaw+.5*dtheta
        p=p+h*vm[...,None]*torch.stack((mid.cos(),mid.sin()),-1)
        yaw=wrap(yaw+dtheta); v=vn
        if return_diagnostics:peak_lat=torch.maximum(peak_lat,(vm.square()*k).abs())
    y=torch.cat((p,yaw[...,None],v[...,None],u),-1)
    if return_diagnostics:return y,dict(peak_lateral_acc=torch.maximum(peak_lat,(v.square()*u[...,1]).abs()))
    return y
