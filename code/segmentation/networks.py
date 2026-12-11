"""Trainable local CNN, attention and four-qubit axial patch classifiers."""
import numpy as np

def init(rng, a, b):
    return (rng.normal(size=(a,b)) / np.sqrt(a)).astype('f')

class Conv:
    """Shared 2x2 convolution across four windows of a 3x3 grid, tanh and pooling."""
    windows=np.array([[0,1,3,4],[1,2,4,5],[3,4,6,7],[4,5,7,8]])
    def __init__(self,rng,channels,width):
        self.p={'cw':init(rng,4*channels,width),'cb':np.zeros(width,'f')}
    def forward(self,x):
        a=x[:,self.windows].reshape(len(x),4,-1)
        h=np.tanh(a@self.p['cw']+self.p['cb'])
        return h.mean(1),(a,h)
    def backward(self,d,cache):
        a,h=cache
        g=(d[:,None]/4)*(1-h*h)
        return {'cw':a.reshape(-1,a.shape[-1]).T@g.reshape(-1,g.shape[-1]),'cb':g.sum((0,1))}

class Attention:
    """One head, nine tokens, learned positions, residual attention and residual feed-forward."""
    def __init__(self,rng,channels,width):
        self.p={n:init(rng,width,width) for n in ['q','k','v','o','f','g']}
        self.p['e']=init(rng,channels,width)
        self.p['pos']=(.03*rng.normal(size=(9,width))).astype('f')
        self.scale=np.float32(1/np.sqrt(width))
    def forward(self,x):
        p=self.p
        t=x@p['e']+p['pos']
        q,k,v=t[:,4]@p['q'],t@p['k'],t@p['v']
        s=(k*q[:,None]).sum(2)*self.scale
        a=np.exp(s-s.max(1,keepdims=True))
        a/=a.sum(1,keepdims=True)
        c=(a[...,None]*v).sum(1)
        r=t[:,4]+c@p['o']
        f=np.tanh(r@p['f'])
        h=np.tanh(r+f@p['g'])
        return h,(x,t,q,k,v,a,c,r,f,h)
    def backward(self,dh,cache):
        x,t,q,k,v,a,c,r,f,h=cache
        p=self.p
        def xy(left,right):
            return left.reshape(-1,left.shape[-1]).T@right.reshape(-1,right.shape[-1])
        d=dh*(1-h*h)
        g={'g':f.T@d}
        df=(d@p['g'].T)*(1-f*f)
        g['f']=r.T@df
        dr=d+df@p['f'].T
        g['o']=c.T@dr
        dc=dr@p['o'].T
        da=(v*dc[:,None]).sum(2)
        ds=a*(da-(a*da).sum(1,keepdims=True))*self.scale
        dq=(ds[...,None]*k).sum(1)
        dk=ds[...,None]*q[:,None]
        dv=a[...,None]*dc[:,None]
        g.update(q=t[:,4].T@dq,k=xy(t,dk),v=xy(t,dv))
        dt=dk@p['k'].T+dv@p['v'].T
        dt[:,4]+=dr+dq@p['q'].T
        g.update(e=xy(x,dt),pos=dt.sum(0))
        return g

B=np.arange(16)
Z0=[B[(B&(1<<i))==0] for i in range(4)]
Z1=[z|(1<<i) for i,z in enumerate(Z0)]
Z=np.stack([1-2*((B>>i)&1) for i in range(4)],axis=1).astype('f')
CNOT=[B^(((B>>i)&1)<<((i+1)%4)) for i in range(4)]
MIX=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],'f')/2

def ry(state,i,angle):
    a,b=state[:,Z0[i]],state[:,Z1[i]]
    c,s=np.cos(angle/2),np.sin(angle/2)
    out=np.empty_like(state)
    out[:,Z0[i]],out[:,Z1[i]]=c*a-s*b,s*a+c*b
    return out

def circuit(angles,weights):
    """4 RY input gates, two blocks of 4 trainable RY gates and 4 ring CNOTs."""
    state=np.zeros((len(angles),16),'f')
    state[:,0]=1
    trace=[]
    for i in range(4):
        ang=angles[:,i,None]
        state=ry(state,i,ang)
        trace.append((i,ang,state,-1))
    for layer in range(2):
        for i in range(4):
            ang=weights[layer,i]
            state=ry(state,i,ang)
            trace.append((i,ang,state,layer))
        for i in range(4):
            state=state[:,CNOT[i]]
            trace.append((i,None,None,layer))
    return (state*state)@Z,(trace,state)

def circuit_back(grad,cache):
    trace,psi=cache
    d=2*psi*(grad@Z.T)
    dx=np.zeros((len(d),4),'f')
    dw=np.zeros((2,4),'f')
    for i,ang,after,layer in reversed(trace):
        if ang is None:
            d=d[:,CNOT[i]]
            continue
        zo,zi=Z0[i],Z1[i]
        da=.5*(d[:,zi]*after[:,zo]-d[:,zo]*after[:,zi]).sum(1)
        if layer<0: dx[:,i]=da
        else: dw[layer,i]=da.sum()
        d=ry(d,i,-ang)
    return dx,dw

class Model:
    """Matched hybrid backbone, bottleneck and output initialization in head ablation."""
    def __init__(self,kind,channels,width,seed):
        self.kind=kind
        rngc,rnga,rngf,rngh=[np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(4)]
        self.conv=Conv(rngc,channels,width) if kind!='transformer' else None
        self.att=Attention(rnga,channels,width) if kind!='cnn' else None
        self.p={}
        for b in [self.conv,self.att]:
            if b: self.p.update(b.p)
        self.width=width
        self.control=kind in ['hybrid_classical','hybrid_vqc']
        dim=width*(int(bool(self.conv))+int(bool(self.att)))
        if self.control:
            self.p['reduce']=init(rngf,dim,4)
            self.p['rb']=np.zeros(4,'f')
            self.p['theta']=(.15*rngf.normal(size=(2,4))).astype('f')
            dim=4
        self.p['out']=init(rngh,dim,4)
        self.p['ob']=np.zeros(4,'f')
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.v={k:np.zeros_like(v) for k,v in self.p.items()}
        self.steps=0

    def forward(self,x):
        features,branches=[],[]
        for branch in [self.conv,self.att]:
            if branch:
                feat,work=branch.forward(x)
                features.append(feat)
                branches.append((branch,work))
        fused=np.concatenate(features,axis=1)
        h,cache,pre=fused,None,None
        if self.control:
            pre=np.tanh(fused@self.p['reduce']+self.p['rb'])
            if self.kind=='hybrid_vqc':
                h,cache=circuit(np.pi*pre,self.p['theta'])
            else:
                th=self.p['theta']
                cache=np.tanh(pre@MIX+th[0])
                h=np.tanh(cache@MIX+th[1])
        return h@self.p['out']+self.p['ob'],(branches,fused,pre,h,cache)

    def learn(self,x,y,lr):
        logits,(branches,fused,pre,h,cache)=self.forward(x)
        logits-=logits.max(1,keepdims=True)
        p=np.exp(logits)
        p/=p.sum(1,keepdims=True)
        loss=-np.log(np.maximum(p[np.arange(len(y)),y],1.e-20)).mean()
        p[np.arange(len(y)),y]-=1
        d=p/len(y)
        g={'out':h.T@d,'ob':d.sum(0)}
        df=d@self.p['out'].T
        if self.control:
            if self.kind=='hybrid_vqc':
                df,g['theta']=circuit_back(df,cache)
                df*=np.pi
            else:
                d2=df*(1-h*h)
                d1=(d2@MIX.T)*(1-cache**2)
                g['theta']=np.stack([d1.sum(0),d2.sum(0)])
                df=d1@MIX.T
            df*=1-pre**2
            g['reduce'],g['rb']=fused.T@df,df.sum(0)
            df=df@self.p['reduce'].T
        for j,(branch,work) in enumerate(branches):
            g.update(branch.backward(df[:,j*self.width:(j+1)*self.width],work))
        self.steps+=1
        for name,weight in self.p.items():
            grad=g[name]
            self.m[name]=.9*self.m[name]+.1*grad
            self.v[name]=.999*self.v[name]+.001*grad**2
            mhat=self.m[name]/(1-.9**self.steps)
            vhat=self.v[name]/(1-.999**self.steps)
            weight-=lr*mhat/(np.sqrt(vhat)+1.e-8)
        return float(loss)
