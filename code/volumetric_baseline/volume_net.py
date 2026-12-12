"""Compact one-level 3-D U-Net: channel-last tensors in N,X,Y,Z,C layout."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def conv(x, weight, bias):
    padded = np.pad(x, ((0,0), (1,1), (1,1), (1,1), (0,0)))
    # Window views are N,X,Y,Z,C,Kx,Ky,Kz; flatten in that order.
    col = np.ascontiguousarray(sliding_window_view(padded,(3,3,3),axis=(1,2,3))).reshape(-1,weight.shape[0])
    return (col @ weight + bias).reshape(*x.shape[:-1], -1), col

def back_conv(grad, col, weight, input_gradient=True):
    b,x,y,z,c = grad.shape
    flat = grad.reshape(-1,c)
    dw, db = col.T @ flat, flat.sum(axis=0)
    if not input_gradient:
        return None, dw, db
    channels = weight.shape[0] // 27
    blocks = (flat @ weight.T).reshape(b,x,y,z,channels,3,3,3)
    pad = np.zeros((b,x+2,y+2,z+2,channels),dtype=grad.dtype)
    for i,j,k in np.ndindex(3,3,3):
        pad[:,i:i+x,j:j+y,k:k+z] += blocks[...,i,j,k]
    return pad[:,1:-1,1:-1,1:-1], dw, db

def pooled(x):
    b,n,m,k,c = x.shape
    return x.reshape(b,n//2,2,m//2,2,k//2,2,c).mean((2,4,6))

def upsample(x):
    return np.repeat(np.repeat(np.repeat(x,2,axis=1),2,axis=2),2,axis=3)

class VolumeNet:
    def __init__(self, seed=20261212, dtype=np.float32):
        rng=np.random.default_rng(seed)
        self.p={}
        for name,ni,no in [('enc',108,4),('low',108,8),('dec',324,4),('head',4,4)]:
            self.p[name] = (rng.standard_normal((ni,no)) * np.sqrt(2/ni)).astype(dtype)
            self.p[name+'b'] = np.zeros(no,dtype=dtype)

    def forward(self,x,training=False):
        p=self.p
        enc,ce=conv(x,p['enc'],p['encb'])
        a=np.maximum(enc,0)
        low,cl=conv(pooled(a),p['low'],p['lowb'])
        merged=np.concatenate([a,upsample(np.maximum(low,0))],axis=-1)
        dec,cd=conv(merged,p['dec'],p['decb'])
        out=np.maximum(dec,0) @ p['head'] + p['headb']
        return (out,(enc,ce,low,cl,dec,cd)) if training else out

    def backward(self,grad,cache):
        enc,ce,low,cl,dec,cd=cache
        p=self.p
        g={'head':np.maximum(dec,0).reshape(-1,4).T@grad.reshape(-1,4), 'headb':grad.sum((0,1,2,3))}
        dm,g['dec'],g['decb']=back_conv((grad@p['head'].T)*(dec>0), cd, p['dec'])
        ds=dm[...,:4]
        dl=pooled(dm[...,4:])*8*(low>0)
        dp,g['low'],g['lowb']=back_conv(dl,cl,p['low'])
        _,g['enc'],g['encb']=back_conv((ds+upsample(dp)/8)*(enc>0),ce,p['enc'],False)
        return g
