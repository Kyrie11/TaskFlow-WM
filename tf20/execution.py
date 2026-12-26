"""Restricted longitudinal maintain and public forecast tests. No future input.
The extra term is in control-logit units, not a hard actuator or a reachability proof.
"""
import torch
from taskflow.physics import step
from . import fast

NAMES=('range','maint','speed','impact','bound','reverse','shared','mod','unknown')
def surface(net,u,x,p,g,b,valid,front,mem,mode):
    # Preserve original relative readout. Aligned front support; approximate fixed tangent.
    angle=x[:,None,:,2]-x[:,:,None,2]
    c=angle.cos()
    d=x[:,None,:,:2]-x[:,:,None,:2]
    t=torch.stack((x[...,2].cos(),x[...,2].sin()),-1)
    along=(d*t[:,:,None]).sum(-1)
    lat=d[...,1]*t[:,:,None,0]-d[...,0]*t[:,:,None,1]
    L,W=b['size'].unbind(-1)
    gap=along-.5*(L[:,:,None]+L[:,None,:]*c.abs()+W[:,None,:]*angle.sin().abs())
    v=x[...,3]
    closing=v[:,None,:]*c-v[:,:,None]
    ok=(along>0)&(along<65)&(lat.abs()<6)&(c>.5)&valid[:,None,:]&valid[:,:,None]
    wt=p[...,1:]*ok
    # Sampled interval violation over two CV forecasts with target headway fixed at birth.
    def cost(z):return ((-z).relu()/10).clamp(max=3)
    threshold=2.+1.2*v[:,:,None]
    if mode=='range':threshold=torch.full_like(threshold,14.)
    slack=gap-threshold
    v0=.5*(cost(slack+.5*closing)+cost(slack+closing))
    coeff=net.coef(u)
    correction=-.35*torch.tanh(coeff[...,2]*(v0*wt).sum(-1))
    if getattr(net,'monitor20',False):
        zero=v*0
        net.use20.append([(wt*v0).sum(-1),correction.abs(),zero,zero,zero,zero,zero,zero])
    if mode in ('range','maint'):return torch.stack((correction,torch.zeros_like(v)),-1)
    # Compare the same focal CV path with two public ego forecasts. No private command.
    e=x[:,0];state=e
    dcost=0.
    for dt in (.5,1.):
        state=step(state,e[...,4:6],dt=.5,substeps=4)
        ref=e[:,:2]+t[:,0]*e[:,3:4]*dt
        shift=((state[:,:2]-ref)[:,None]*t).sum(-1)
        base=slack[...,0]+dt*closing[...,0]
        dcost=dcost+.5*(cost(base+shift)-cost(base))
    speed=((state[:,None,3]-e[:,None,3])/10).expand_as(v)
    f=front*ok[...,0].float()
    if getattr(net,'monitor20',False):
        net.use20[-1][2:6]=[f,f*(1-p[...,1]),f*dcost.abs(),f*dcost.abs()*(1-p[...,1])]
    if mode=='speed':dcost=dcost*0
    if mode=='reverse':dcost=-dcost
    if mode=='bound':dcost=dcost*p[...,1]
    phi=torch.stack((speed,dcost),-1)
    gate=f
    if mode in ('shared','mod','unknown'):
        zone,phi_zone=fast.zone(x,valid,b,g,False)
        zone=zone*(1-f)
        phi=f[...,None]*phi+zone[...,None]*phi_zone
        gate=f+zone
        # One scalar, bounded resource-specific slope. Unknown suppresses type correction only.
        if mode=='mod':phi=phi*(1+.25*(f-zone)*coeff[...,3].tanh())[...,None]
    drive=gate*(coeff[...,:2]*phi).sum(-1)
    # Do not transport drive from one role to another.
    role=f if mode not in ('shared','mod','unknown') else f-zone
    old=mem.get('drive20',torch.zeros_like(v))
    drive=.3*drive+.7*old*gate*(role==mem.get('role20',role))
    mem.update(role20=role,drive20=drive)
    if getattr(net,'monitor20',False):
        net.use20[-1][6:]=[gate-f,(.5*torch.tanh(drive/.5)).abs()]
    return torch.stack((correction+.5*torch.tanh(drive/.5),torch.zeros_like(v)),-1)
