"""Restricted maintain-gap probe. Metres in the focal frame, only attained states.
The constants define a test basis, never a safety certificate or a human label.
"""
import torch
from taskflow.oracle15 import relative
NAMES=('gap','geo','link','fallback')
def features(x,p,b):
    yaw=x[...,2,None]
    d=x[:,None,:,:2]-x[:,:,None,:2]
    longitudinal=d[...,0]*yaw.cos()+d[...,1]*yaw.sin()
    lengths=b['size'][...,0]
    sep=longitudinal-.5*(lengths[:,:,None]+lengths[:,None,:])
    v=x[...,3]; dv=v[:,None,:]-v[:,:,None]
    slack=sep-2.-1.2*v[:,:,None]
    # Evaluate before averaging over candidates (positive-part violation is nonlinear).
    pair=torch.stack([(slack/20).clamp(-3,3),(-slack/10).clamp(0,3),
                      ((slack+dv)/20).clamp(-3,3),(dv/10).clamp(-3,3)],-1)
    q=p[...,1:]
    z=torch.cat([p.sum(-1,keepdim=True),q.sum(-1,keepdim=True),(q[...,None]*pair).sum(-2)],-1)
    return z,slack[...,0],dv[...,0]

def response(net,u,x,front,p,memory,s,slack,dv,delta_v):
    # Public ego projection versus constant speed. Same slope map for all recipients.
    from taskflow.physics import step
    e=x[:,0]
    nxt=step(e,e[...,4:6],dt=1.,substeps=8)
    tangent=torch.stack([x[...,2].cos(),x[...,2].sin()],-1)
    ref=e[:,:2]+torch.stack([e[:,2].cos(),e[:,2].sin()],-1)*e[:,3:4]
    shift=((nxt[:,:2]-ref)[:,None]*tangent).sum(-1)
    base=slack+dv
    change=((-base-shift).relu()-(-base).relu())/5
    phi=torch.stack([delta_v,change.clamp(-2,2)],-1)
    gate=front
    if s=='link':gate=front*p[...,1]
    if s=='fallback':
        # Unknown binding defaults to the geometric gate. No trusted geometric role -> zero residual.
        trust=p[...,1:].amax(-1).clamp(0,1)
        gate=front*(1-trust+trust*p[...,1])
    w=net.coef(u)[...,:2]
    drive=gate*(w*phi).sum(-1)
    old=memory.get('drive19',torch.zeros_like(drive))
    state=.7*old*front+.3*drive
    memory['drive19']=state
    return torch.stack([.5*torch.tanh(state/.5),torch.zeros_like(state)],-1)
