import hashlib
import numpy as np

def sample_id(s):
    return int(hashlib.sha256(('panel20|'+str(s)).encode()).hexdigest()[:12],16)/16**12

def select(sid,role,train):
    # Prefix-only inclusion. Known lane-pair flag at frame 10, not ever_shared or future events.
    flag=((role[:,1:]%2)==1).any(1)
    random=np.array([sample_id(s)<(.0625 if train else .10) for s in sid])
    return np.flatnonzero(flag|random),dict(initial=int(flag.sum()),random=int(random.sum()),overlap=int((flag&random).sum()))
