"""Finite differences on a smooth-neighborhood point for every trainable tensor group."""
import json
import numpy as np
from volume_net import VolumeNet

def check():
    model=VolumeNet(seed=36,dtype=np.float64)
    rng=np.random.default_rng(93)
    x=rng.normal(size=(1,4,6,4,4)); upstream=rng.normal(size=x.shape) / x.size
    _,cache=model.forward(x,training=True);g=model.backward(upstream,cache)
    errors=[]
    for name,weight in model.p.items():
        for i in rng.choice(weight.size,size=min(8,weight.size),replace=False):
            idx=np.unravel_index(i,weight.shape);v=weight[idx];step=1e-7
            weight[idx]=v+step;plus=np.sum(model.forward(x)*upstream)
            weight[idx]=v-step;minus=np.sum(model.forward(x)*upstream)
            weight[idx]=v
            errors.append(abs((plus-minus)/(2*step)-g[name][idx]))
    result={'components_checked':len(errors),'maximum_absolute_gradient_error':float(max(errors))}
    if max(errors)>1e-6: raise ValueError(result)
    return result

if __name__=='__main__': print(json.dumps(check()))
