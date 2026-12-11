"""Numerically check analytic CPU gradients before interpreting the circuit ablation."""
import json
from pathlib import Path
import numpy as np
from networks import Model, circuit, circuit_back

def check():
    rng=np.random.default_rng(13881)
    x=rng.normal(size=(9,9,4)).astype('f')
    y=rng.integers(4,size=len(x))
    delta=.005
    out={}
    for name in ['cnn','transformer','hybrid_classical','hybrid_vqc']:
        model=Model(name,4,12,614)
        model.learn(x,y,0)
        def objective():
            z=model.forward(x)[0].astype(float)
            return np.mean(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y])
        errors=[]
        for key,v in model.p.items():
            for _ in range(3):
                idx=np.unravel_index(rng.integers(v.size),v.shape)
                base=v[idx].item()
                v[idx]=base+delta
                a=objective()
                v[idx]=base-delta
                b=objective()
                v[idx]=base
                errors.append(abs((a-b)/(2*delta)-float(model.m[key][idx])/.1))
        out[name]={'components_checked':len(errors),'maximum_absolute_error':max(errors)}
    results=circuit(np.zeros((3,4),'f'),np.zeros((2,4),'f'))[0]
    out['all_zero_rotations_expectations']=results[0].tolist()
    if max(v['maximum_absolute_error'] for v in out.values() if isinstance(v,dict))>5.e-4 or not np.allclose(results,1):
        raise RuntimeError(out)
    (Path(__file__).parent/'gradient_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    return out
if __name__=='__main__':print(check())
