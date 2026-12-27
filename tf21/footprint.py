"""Signed separating-axis margin in metres, for broadcast [x,y,yaw] arrays."""
import numpy as np
def margin(a,b,L,W,l,w):
    d=b[...,:2]-a[...,:2]
    t=a[...,2];u=b[...,2]
    c=np.abs(np.cos(t-u));s=np.abs(np.sin(t-u))
    along=lambda h:np.abs(d[...,0]*np.cos(h)+d[...,1]*np.sin(h))
    lat=lambda h:np.abs(d[...,1]*np.cos(h)-d[...,0]*np.sin(h))
    return np.maximum.reduce([along(t)-.5*(L+c*l+s*w),lat(t)-.5*(W+s*l+c*w),
            along(u)-.5*(l+c*L+s*W),lat(u)-.5*(w+s*L+c*W)])
def occupancy(q,pt,pad=.5):
    d=pt-q[:,:2];h=q[:,3]
    return (abs(d[:,0]*np.cos(h)+d[:,1]*np.sin(h))<=q[:,4]/2+pad)&(abs(d[:,1]*np.cos(h)-d[:,0]*np.sin(h))<=q[:,5]/2+pad)
def support(e,z,points):
    best=np.inf;offset=0;duration=0
    for r in points:
        a=np.flatnonzero(occupancy(e,r['point']));b=np.flatnonzero(occupancy(z,r['point']))
        if not len(a) or not len(b):continue
        i,j=np.meshgrid(a,b,indexing='ij')
        clear=abs(e[i,2]-z[j,2])<=.5*(e[i,6]+z[j,6])
        tick=np.where(clear,abs(i-j),np.inf)
        if tick.min()<best:
            best=tick.min();offset=(i-j)[np.unravel_index(tick.argmin(),tick.shape)]
        duration=max(duration,int((tick==0).sum()))
    return [int(np.isfinite(best)),int(best<=20),int(best==0),.1*duration,
            .1*best if np.isfinite(best) else np.nan,.1*offset if np.isfinite(best) else np.nan]
