"""Spiking network components with online, local eligibility propagation.

Luxdona uses this network through luxdona_bridge.py for relevance reranking
and sampled document learning; the bridge manages checkpoint persistence.
Fixed-feedback signals approximate network-wide loss gradients. GQA carries
key/value eligibility traces in its cache and applies local softmax derivatives.
This is approximate online e-prop, not exact backpropagation through time.
"""
from __future__ import annotations
import json, os, tempfile
from pathlib import Path
import numpy as np

class SpikePopulation:
    """Leaky integrate-and-fire neurons with three-factor e-prop updates."""
    def __init__(self, n_in, n_out, rng, decay=0.8, threshold=0.5, signal_dim=None):
        self.n_in,self.n_out=n_in,n_out
        self.decay,self.threshold=decay,threshold
        signal_dim=n_out if signal_dim is None else signal_dim
        self.weight=rng.normal(0,0.4/(n_in**0.5),size=(n_out,n_in)).astype(np.float64)
        self.bias=np.full(n_out,0.08,dtype=np.float64)
        self.feedback=rng.normal(0,1/(n_out**0.5),size=(n_out,signal_dim)).astype(np.float64)
        self.membrane=np.zeros(n_out);self.spike=np.zeros(n_out)
        self.trace_w=np.zeros((n_out,n_in));self.trace_b=np.zeros(n_out)
        self.elig_w=np.zeros((n_out,n_in));self.elig_b=np.zeros(n_out);self.prev_pseudo=np.zeros(n_out)

    def step(self,x):
        x=np.asarray(x,dtype=np.float64).reshape(self.n_in)
        previous=self.spike.copy()
        self.membrane=self.decay*self.membrane+self.weight@x+self.bias-self.threshold*previous
        self.spike=(self.membrane>=self.threshold).astype(np.float64)
        # Triangular surrogate derivative of the spike threshold.
        pseudo=np.maximum(0.0,1.0-np.abs((self.membrane-self.threshold)/self.threshold))/self.threshold
        factor=self.decay-self.threshold*self.prev_pseudo
        self.elig_w=factor[:,None]*self.elig_w+np.broadcast_to(x,(self.n_out,self.n_in))
        self.elig_b=factor*self.elig_b+1.0
        self.trace_w=pseudo[:,None]*self.elig_w
        self.trace_b=pseudo*self.elig_b
        self.prev_pseudo=pseudo
        return self.spike.copy()

    def learn(self,signal,rate):
        signal=np.asarray(signal,dtype=np.float64).reshape(self.n_out)
        self.weight-=rate*signal[:,None]*self.trace_w
        self.bias-=rate*signal*self.trace_b

    def arrays(self,prefix):
        return {prefix+k:getattr(self,k) for k in ('weight','bias','feedback','membrane','spike','trace_w','trace_b','elig_w','elig_b','prev_pseudo')}
    def restore(self,arrays,prefix):
        for k,v in self.arrays(prefix).items():
            val=np.asarray(arrays[k]);
            if val.shape!=v.shape or not np.isfinite(val).all():raise ValueError('Invalid checkpoint array: '+k)
            setattr(self,k[len(prefix):],val.copy())

class SpikeGQA:
    """GQA over a bounded spike history, with independent Q/K/V/output cells."""
    def __init__(self,dim,q_heads,kv_heads,window,rng):
        if dim%q_heads or q_heads%kv_heads:raise ValueError('invalid GQA grouping')
        self.dim,self.q_heads,self.kv_heads,self.window=dim,q_heads,kv_heads,window
        self.head_dim=dim//q_heads; kv_dim=kv_heads*self.head_dim
        self.q=SpikePopulation(dim,dim,rng,signal_dim=0);self.k=SpikePopulation(dim,kv_dim,rng,signal_dim=0)
        self.v=SpikePopulation(dim,kv_dim,rng,signal_dim=0);self.o=SpikePopulation(dim,dim,rng)
        self.key_cache=np.zeros((window,kv_heads,self.head_dim));self.value_cache=np.zeros_like(self.key_cache);self.count=0
        self.key_trace_w=np.zeros((window,kv_dim,dim));self.key_trace_b=np.zeros((window,kv_dim))
        self.value_trace_w=np.zeros_like(self.key_trace_w);self.value_trace_b=np.zeros_like(self.key_trace_b)
    def step(self,x):
        q=self.q.step(x).reshape(self.q_heads,self.head_dim)
        k=self.k.step(x).reshape(self.kv_heads,self.head_dim);v=self.v.step(x).reshape(self.kv_heads,self.head_dim)
        if self.count>=self.window:
            self.key_cache[:-1]=self.key_cache[1:];self.value_cache[:-1]=self.value_cache[1:]
            self.key_trace_w[:-1]=self.key_trace_w[1:];self.key_trace_b[:-1]=self.key_trace_b[1:]
            self.value_trace_w[:-1]=self.value_trace_w[1:];self.value_trace_b[:-1]=self.value_trace_b[1:]
            self.count=self.window-1
        self.key_cache[self.count]=k;self.value_cache[self.count]=v
        self.key_trace_w[self.count]=self.k.trace_w;self.key_trace_b[self.count]=self.k.trace_b
        self.value_trace_w[self.count]=self.v.trace_w;self.value_trace_b[self.count]=self.v.trace_b
        self.count+=1
        y=np.zeros((self.q_heads,self.head_dim));group=self.q_heads//self.kv_heads
        for h in range(self.q_heads):
            g=h//group; scores=self.key_cache[:self.count,g]@q[h]/np.sqrt(self.head_dim)
            probs=np.exp(scores-np.max(scores));probs/=probs.sum();y[h]=probs@self.value_cache[:self.count,g]
        return self.o.step(y.reshape(self.dim))
    @staticmethod
    def local_attention_signals(q,keys,values,signal):
        """Analytic local softmax VJP with grouped key/value heads.

        This is local, current-timestep algebra inside one attention layer;
        it neither unrolls time nor backpropagates through the network.
        """
        heads,head_dim=q.shape;steps,groups,actual_dim=keys.shape
        if actual_dim!=head_dim or values.shape!=keys.shape or heads%groups or signal.shape!=q.shape:
            raise ValueError('attention derivative shape mismatch')
        dq=np.zeros_like(q);dk=np.zeros_like(keys);dv=np.zeros_like(values)
        share=heads//groups;scale=np.sqrt(head_dim)
        for h in range(heads):
            g=h//share;z=keys[:,g]@q[h]/scale
            prob=np.exp(z-np.max(z));prob/=np.sum(prob)
            dv[:,g]+=prob[:,None]*signal[h]
            local=values[:,g]@signal[h]
            ds=prob*(local-np.dot(prob,local))
            dq[h]=ds@keys[:,g]/scale
            dk[:,g]+=ds[:,None]*q[h]/scale
        return dq,dk,dv

    def learn(self,error,rate):
        # Build forward output-eligibility contributions for each Q/K/V
        # synapse, then contract them with an independently broadcast learning
        # signal. No autograd, temporal unrolling, or backward network pass.
        signal=(self.o.feedback@np.asarray(error,dtype=np.float64).reshape(self.dim)).reshape(self.q_heads,self.head_dim)
        q=self.q.spike.reshape(self.q_heads,self.head_dim)
        keys=self.key_cache[:self.count];values=self.value_cache[:self.count]
        share=self.q_heads//self.kv_heads;d=self.head_dim;scale=np.sqrt(d)
        qgw=np.zeros_like(self.q.weight);qgb=np.zeros_like(self.q.bias)
        kgw=np.zeros_like(self.k.weight);kgb=np.zeros_like(self.k.bias)
        vgw=np.zeros_like(self.v.weight);vgb=np.zeros_like(self.v.bias)
        for h in range(self.q_heads):
            g=h//share;qsl=slice(h*d,(h+1)*d);ksl=slice(g*d,(g+1)*d)
            scores=keys[:,g]@q[h]/scale;prob=np.exp(scores-np.max(scores));prob/=prob.sum()
            y=prob@values[:,g]
            for output_dim in range(d):
                learning=signal[h,output_dim]
                # dy_d / dq_i; each Q spike has an online synaptic trace.
                d_y_q=(prob*(values[:,g,output_dim]-y[output_dim]))@keys[:,g]/scale
                qgw[qsl]+=learning*d_y_q[:,None]*self.q.trace_w[qsl]
                qgb[qsl]+=learning*d_y_q*self.q.trace_b[qsl]
                for t in range(self.count):
                    # Cached K traces preserve the influence of earlier inputs.
                    d_y_k=prob[t]*(values[t,g,output_dim]-y[output_dim])*q[h]/scale
                    kgw[ksl]+=learning*d_y_k[:,None]*self.key_trace_w[t,ksl]
                    kgb[ksl]+=learning*d_y_k*self.key_trace_b[t,ksl]
                    # The value output coordinate depends on its matching spike.
                    vi=g*d+output_dim
                    vgw[vi]+=learning*prob[t]*self.value_trace_w[t,vi]
                    vgb[vi]+=learning*prob[t]*self.value_trace_b[t,vi]
        for pop,gw,gb in ((self.q,qgw,qgb),(self.k,kgw,kgb),(self.v,vgw,vgb)):
            pop.weight-=rate*gw;pop.bias-=rate*gb
        self.o.learn(signal.reshape(-1),rate)

    def populations(self):return (('q',self.q),('k',self.k),('v',self.v),('o',self.o))

class SpikingMemoryNetwork:
    """Seven SSM-like LIF blocks, each with two independent spiking GQA modules."""
    def __init__(self,dim=16,q_heads=4,kv_heads=2,window=8,seed=17,parameter_cap=80_000_000):
        if not isinstance(parameter_cap,int) or not 0 < parameter_cap <= 80_000_000:raise ValueError("Parameter cap must be within 1..80,000,000")
        if self.parameter_estimate(dim,q_heads,kv_heads)>parameter_cap:raise ValueError("Parameter cap exceeded")
        self.parameter_cap=parameter_cap
        # Traces, membrane state, caches and staging require more RAM than
        # parameters alone. Refuse allocations that risk exhausting the host.
        estimate=(self.parameter_estimate(dim,q_heads,kv_heads)*6 + 7*2*2*window*(kv_heads*(dim//q_heads))*dim)*8
        try:
            fields=Path('/proc/meminfo').read_text().splitlines()
            available=int(next(line for line in fields if line.startswith('MemAvailable:')).split()[1])*1024
            if estimate>available*0.40:raise MemoryError('Insufficient available RAM for a safe model allocation')
        except (OSError,StopIteration):
            if estimate>512*1024*1024:raise MemoryError('Cannot establish available memory for a large allocation')
        if dim%q_heads or q_heads%kv_heads:raise ValueError('invalid head configuration')
        self.dim,self.q_heads,self.kv_heads,self.window,self.seed=dim,q_heads,kv_heads,window,seed
        rng=np.random.default_rng(seed);self.blocks=[]
        for _ in range(7):
            self.blocks.append((SpikePopulation(dim,dim,rng),SpikeGQA(dim,q_heads,kv_heads,window,rng),SpikeGQA(dim,q_heads,kv_heads,window,rng)))
        self.readout=rng.normal(0,0.2/np.sqrt(dim),size=(dim,dim));self.trace_readout=np.zeros((dim,dim));self.last_output=np.zeros(dim);self.steps=0
        self.feature_slots=list(range(dim))
        self.growth_state={'samples':0,'loss_sum':0.0,'best':None,'bad_windows':0,'cooldown':0,'events':0,'status':'monitoring'}
    @staticmethod
    def parameter_estimate(dim,q_heads,kv_heads):
        if dim<1 or q_heads<1 or kv_heads<1 or dim%q_heads or q_heads%kv_heads:
            raise ValueError('invalid head configuration')
        kv=kv_heads*(dim//q_heads)
        # Each population: weight + bias + fixed feedback. Readout is trainable.
        full=2*dim*dim+dim  # SSM/output populations include fixed feedback
        query=dim*dim+dim
        small=kv*dim+kv
        return 7*(full+2*(query+2*small+full))+dim*dim

    def parameter_counts(self):
        pops=[]
        for s,a,b in self.blocks:
            pops.extend([s,*(v for _,v in a.populations()),*(v for _,v in b.populations())])
        trainable=self.readout.size+sum(p.weight.size+p.bias.size for p in pops)
        fixed=sum(p.feedback.size for p in pops)
        return {'trainable':int(trainable),'fixed_feedback':int(fixed),'total':int(trainable+fixed),'cap':self.parameter_cap}

    def grow(self,new_dim):
        """Return a wider model, preserving existing parameter/state coordinates.

        Growth is explicit; newly introduced dimensions are initialized, and
        behavior need not remain numerically identical (attention scaling changes).
        Caller must place old external vectors into the returned index mapping.
        """
        if new_dim<=self.dim:raise ValueError('Growth requires a larger dimension')
        if self.parameter_estimate(new_dim,self.q_heads,self.kv_heads)>self.parameter_cap:
            raise ValueError('Parameter cap exceeded')
        fresh=type(self)(dim=new_dim,q_heads=self.q_heads,kv_heads=self.kv_heads,
                         window=self.window,seed=self.seed,parameter_cap=self.parameter_cap)
        old_head=self.dim//self.q_heads;new_head=new_dim//self.q_heads
        full=np.array([h*new_head+j for h in range(self.q_heads) for j in range(old_head)])
        small=np.array([h*new_head+j for h in range(self.kv_heads) for j in range(old_head)])
        def transfer(old,new,out_idx,in_idx):
            # Old neurons do not acquire random incoming connections merely
            # because new dimensions appeared; all prior values remain intact.
            new.weight[out_idx,:]=0
            for attr in ('weight','trace_w','elig_w'):
                getattr(new,attr)[np.ix_(out_idx,in_idx)]=getattr(old,attr)
            if old.feedback.shape[1]:
                new.feedback[out_idx,:]=0
                new.feedback[np.ix_(out_idx,in_idx)]=old.feedback
            for attr in ('bias','membrane','spike','trace_b','elig_b','prev_pseudo'):
                getattr(new,attr)[out_idx]=getattr(old,attr)
        for (os,oa,ob),(ns,na,nb) in zip(self.blocks,fresh.blocks):
            transfer(os,ns,full,full)
            for old,new in ((oa,na),(ob,nb)):
                for name in ('q','k','v','o'):
                    transfer(getattr(old,name),getattr(new,name),small if name in ('k','v') else full,full)
                new.key_cache[:,:,:old_head]=old.key_cache
                new.value_cache[:,:,:old_head]=old.value_cache
                for name in ('key_trace_w','value_trace_w'):
                    dst=getattr(new,name);src=getattr(old,name)
                    dst[:,small[:,None],full[None,:]]=src
                for name in ('key_trace_b','value_trace_b'):
                    getattr(new,name)[:,small]=getattr(old,name)
                new.count=old.count
        fresh.readout[full,:]=0
        fresh.readout[np.ix_(full,full)]=self.readout
        fresh.trace_readout[np.ix_(full,full)]=self.trace_readout
        fresh.last_output[full]=self.last_output;fresh.steps=self.steps
        fresh.feature_slots=[int(full[i]) for i in self.feature_slots]
        fresh.growth_state=dict(self.growth_state)
        return fresh,full

    def step(self,x):
        x=np.asarray(x,dtype=np.float64).reshape(self.dim)
        for s,a,b in self.blocks:
            x=0.95*x+0.05*s.step(x)
            x=0.95*x+0.05*a.step(x)
            x=0.95*x+0.05*b.step(x)
        self.trace_readout=np.outer(np.ones(self.dim),x)
        self.last_output=self.readout@x;self.steps+=1
        return self.last_output.copy()
    def learn(self,target,rate=0.001):
        target=np.asarray(target,dtype=np.float64).reshape(self.dim);error=self.last_output-target
        self.readout-=rate*np.outer(error,self.trace_readout[0])
        # Random fixed feedback maps the global output error to local learning
        # signals. This is a documented online approximation to e-prop.
        for s,a,b in self.blocks:
            s.learn(s.feedback@error,rate)
            a.learn(error,rate)
            b.learn(error,rate)
        return float(np.mean(error**2))
    def observe_and_maybe_grow(self, loss, *, window_size=128, patience=3,
                               min_improvement=0.01, loss_floor=0.01, cooldown=512):
        """Grow after sustained weak learning, subject to the configured cap.

        This is a simple online policy, not evidence that growth helps. The
        window/cooldown counters and feature mapping are checkpointed.
        """
        if window_size<1 or patience<1 or not np.isfinite(loss) or loss<0:
            raise ValueError('Invalid growth observation or configuration')
        state=self.growth_state
        state['samples']+=1;state['loss_sum']+=float(loss)
        if state['cooldown']>0:state['cooldown']-=1
        if state['samples']<window_size:return self
        avg=state['loss_sum']/state['samples'];state['samples']=0;state['loss_sum']=0.0
        if state['best'] is None or avg < state['best']*(1.0-min_improvement):
            state['best']=avg;state['bad_windows']=0;state['status']='improving';return self
        state['bad_windows']+=1
        if avg<=loss_floor or state['bad_windows']<patience or state['cooldown']>0:
            state['status']='monitoring';return self
        next_dim=self.dim+self.q_heads*2
        if self.parameter_estimate(next_dim,self.q_heads,self.kv_heads)>self.parameter_cap:
            state['status']='parameter_cap_reached';return self
        try:
            grown,_=self.grow(next_dim)
        except MemoryError:
            state['status']='waiting_for_memory';state['cooldown']=cooldown;return self
        grown.growth_state.update({'best':None,'bad_windows':0,'cooldown':cooldown,
                                   'events':state['events']+1,'status':'grew'})
        return grown

    def arrays(self):
        out={'readout':self.readout,'trace_readout':self.trace_readout,'last_output':self.last_output,'steps':np.array([self.steps],dtype=np.int64)}
        for i,(s,a,b) in enumerate(self.blocks):
            out.update(s.arrays(f'b{i}.ssm.'))
            for j,att in enumerate((a,b)):
                pre=f'b{i}.a{j}.'
                out[pre+'keys']=att.key_cache;out[pre+'values']=att.value_cache;out[pre+'count']=np.array([att.count],dtype=np.int64)
                out[pre+'key_trace_w']=att.key_trace_w;out[pre+'key_trace_b']=att.key_trace_b
                out[pre+'value_trace_w']=att.value_trace_w;out[pre+'value_trace_b']=att.value_trace_b
                for name,pop in att.populations():out.update(pop.arrays(pre+name+'.'))
        return out
    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        meta={'version':3,'dim':self.dim,'q_heads':self.q_heads,'kv_heads':self.kv_heads,'window':self.window,'seed':self.seed,'parameter_cap':self.parameter_cap,'feature_slots':self.feature_slots,'growth_state':self.growth_state}
        fd,tmp=tempfile.mkstemp(prefix='.spike-',dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as f:
                np.savez_compressed(f,metadata=np.array(json.dumps(meta)),**self.arrays());f.flush();os.fsync(f.fileno())
            # Re-open and compare every state array before publishing;
            # allow_pickle is never used.
            restored=self.load(tmp)
            expected=self.arrays();actual=restored.arrays()
            if expected.keys()!=actual.keys() or any(not np.array_equal(expected[k],actual[k]) for k in expected):
                raise RuntimeError('Checkpoint state comparison failed')
            if restored.feature_slots!=self.feature_slots or restored.growth_state!=self.growth_state:
                raise RuntimeError('Checkpoint metadata comparison failed')
            os.replace(tmp,path)
            d=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(d);os.close(d)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata']));
            if meta.pop('version')!=3:raise ValueError('Unsupported checkpoint version')
            slots=meta.pop('feature_slots');growth=meta.pop('growth_state')
            meta['parameter_cap']=min(meta['parameter_cap'],80_000_000)
            net=cls(**meta)
            if not isinstance(slots,list) or len(set(slots))!=len(slots) or not all(isinstance(i,int) and 0<=i<net.dim for i in slots):raise ValueError('Invalid feature mapping')
            if not isinstance(growth,dict) or set(growth)!=set(net.growth_state):raise ValueError('Invalid growth state')
            net.feature_slots=slots;net.growth_state=growth
            for k in ('readout','trace_readout','last_output'):
                val=np.asarray(data[k]);expected=getattr(net,k)
                if val.shape!=expected.shape or not np.isfinite(val).all():raise ValueError('Invalid '+k)
                setattr(net,k,val.copy())
            net.steps=int(data['steps'][0])
            for i,(s,a,b) in enumerate(net.blocks):
                s.restore(data,f'b{i}.ssm.')
                for j,att in enumerate((a,b)):
                    pre=f'b{i}.a{j}.'
                    for k,attr in (('keys','key_cache'),('values','value_cache'),('key_trace_w','key_trace_w'),('key_trace_b','key_trace_b'),('value_trace_w','value_trace_w'),('value_trace_b','value_trace_b')):
                        val=np.asarray(data[pre+k]);expected=getattr(att,attr)
                        if val.shape!=expected.shape or not np.isfinite(val).all():raise ValueError('Invalid attention cache')
                        setattr(att,attr,val.copy())
                    att.count=int(data[pre+'count'][0])
                    if not 0<=att.count<=att.window:raise ValueError('Invalid attention cache count')
                    for name,pop in att.populations():pop.restore(data,pre+name+'.')
            return net
