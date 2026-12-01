"""Online relevance reranking and learning for Luxdona.

Luxdona initializes this bridge at startup and uses it for retrieval and
sampled document learning. Learning signals are heuristic pseudo-labels;
they are not verified relevance judgments.
"""
from __future__ import annotations
from pathlib import Path
import sys
import threading
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
from luxdona_nuance import MemoryWorthinessDetector
from spiking_eprop import SpikingMemoryNetwork

class NuanceLearner:
    def __init__(self,network=None,*,learning_rate=0.001,model_weight=0.5):
        self.network=network if network is not None else SpikingMemoryNetwork()
        if not 0<=model_weight<=1:raise ValueError('model_weight must be between 0 and 1')
        self.learning_rate=float(learning_rate);self.model_weight=float(model_weight)
        self._lock=threading.RLock()
    def rank(self,lux,query,*,top_k=5,learn=True):
        if lux.above is None or lux.store is None:raise RuntimeError('Luxdona is not initialized')
        with self._lock:
            return self._rank(lux,query,top_k=top_k,learn=learn)
    def _rank(self,lux,query,*,top_k,learn):
        found=lux.above.run(query)
        query_vec=np.asarray(lux.above.last_query_vector,dtype=np.float64)
        return self._score_candidates(lux,query_vec,found,top_k=top_k,learn=learn)

    def learn_document(self,lux,text,vector,checkpoint):
        """Learn from a sampled document chunk and its nearest stored memories."""
        with self._lock:
            query_vec=np.asarray(vector,dtype=np.float64)
            if query_vec.ndim!=1 or query_vec.size!=lux.swarm.dim or not np.isfinite(query_vec).all():
                raise ValueError('Invalid document embedding')
            found=lux.store.search(query_vec,top_k=5)
            if found:
                self._score_candidates(lux,query_vec,found,top_k=5,learn=True)
            else:
                # No stored memories yet: still let the chunk teach one step.
                self._score_candidates(lux,query_vec,[(None,1.0,{'text':text})],top_k=1,learn=True,document_vector=query_vec)
            self.network.save(checkpoint)

    def save(self,checkpoint):
        with self._lock:
            self.network.save(checkpoint)

    def _score_candidates(self,lux,query_vec,found,*,top_k,learn,document_vector=None):
        query_norm=np.linalg.norm(query_vec)
        rows=[]
        for memory_id,baseline,metadata in found:
            metadata=dict(metadata or {});vec=document_vector if memory_id is None else lux.store.load_vector(memory_id)
            if vec is None:continue
            vec=np.asarray(vec,dtype=np.float64);norm=np.linalg.norm(vec)
            semantic=float(np.dot(query_vec,vec)/(query_norm*norm)) if query_norm>1e-12 and norm>1e-12 else 0.0
            text=str(metadata.get('query') or metadata.get('text') or metadata.get('summary') or '')
            # Memory Core-derived emotional salience is a weak teaching signal.
            moment=MemoryWorthinessDetector.analyze_moment(text,str(metadata.get('response') or ''),'luxdona_rerank')
            emotional=float(moment.worthiness_score)
            teacher=float(np.clip(0.8*max(0.0,semantic)+0.2*emotional,0,1))
            network=self.network;dim=network.dim;slots=network.feature_slots;base_dim=len(slots)
            if base_dim<5:raise ValueError('At least five input feature slots are required')
            features=np.zeros(dim,dtype=np.float64)
            # Fixed source features retain their positions across automatic growth.
            base=np.zeros(base_dim,dtype=np.float64)
            chunks=np.array_split(query_vec*vec,base_dim-4)
            base[:base_dim-4]=[float(np.tanh(np.sum(chunk))) for chunk in chunks]
            base[base_dim-4:]=[max(0.0,semantic),emotional,float(np.clip(baseline,0,1)),1.0]
            features[slots]=base
            out=network.step(features)
            prediction=float(np.mean(out[slots]))
            loss=network.learn(np.full(dim,teacher),rate=self.learning_rate) if learn else None
            score=(1-self.model_weight)*float(baseline)+self.model_weight*float(np.clip(prediction,0,1))
            if loss is not None:self.network=network.observe_and_maybe_grow(loss)
            rows.append({**metadata,'memory_id':memory_id,'score':score,'baseline_score':float(baseline),
                         'model_score':prediction,'teacher_score':teacher,'loss':loss})
        rows.sort(key=lambda row:row['score'],reverse=True)
        return rows[:top_k]
