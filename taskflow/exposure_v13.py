"""Factorize explicit exposure delivery while retaining identical public GRU
history in every variant. No task labels or private command is accessed."""
import torch
from .features_v11 import context

def features(x,valid,b,mode):
    f=context(x,valid,b,'v11_exposure')
    z=f[...,32:]
    other=valid.clone();other[:,0]=False
    if mode=='v13_ego_only':
        return torch.cat((f[...,:32],z*(~other)[...,None]),dim=-1)
    # Remove self-token exposure in all non-ego tests. The relative and
    # resource slots + public history, including applied a/k, remain unchanged.
    z=z*other[...,None]
    if mode in ('v13_no_self','v13_residual'):return torch.cat((f[...,:32],z),-1)
    # Same +1s delta values in the common gate. Preserve all masks when
    # ablating values. Generic and typed blocks form a clean 2x2.
    if mode not in ('v13_mask','v13_generic','v13_typed','v13_both'):
        raise ValueError(mode)
    keep={6,7,13,15}
    if mode in ('v13_generic','v13_both'):keep.update((0,1,2,3,4,10,11,12))
    if mode in ('v13_typed','v13_both'):keep.update((5,8,9,14))
    # v13_both is bitwise the same computation as no_self, used as an alias.
    return torch.cat((f[...,:32],z*z.new_tensor([float(j in keep) for j in range(16)])),-1)
