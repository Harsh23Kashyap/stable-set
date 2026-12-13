"""NumPy-only attention estimators; no Torch or FAISS import."""
import hashlib
import numpy as np

def dots(keys,query):return np.einsum('ij,j->i',keys,query,optimize=False)
def order(scores):return np.lexsort((np.arange(len(scores)),-scores))
def normalize(logweights,values):
 weights=np.exp(logweights-logweights.max())
 return np.einsum('i,ij->j',weights,values,optimize=False)/weights.sum()
def priority_ids(query,keys,uniforms,ids):
 ids=np.asarray(ids,dtype=np.int64);scores=dots(keys[ids],query);priorities=scores-np.log(uniforms[ids]);rank=np.lexsort((ids,-priorities))
 return ids[rank],scores[rank],priorities[rank]
def estimate_priority(query,keys,values,uniforms,ids,local_scores,local_values):
 ids,scores,priorities=priority_ids(query,keys,uniforms,ids)
 threshold=float(priorities[-1]);selected=ids[:-1]
 adjusted=np.maximum(scores[:-1],threshold)
 output=normalize(np.concatenate((adjusted,local_scores)),np.concatenate((values[selected],local_values)))
 return output,ids,threshold

def estimate_subset(query,keys,values,ids,log_factors,local_scores,local_values):
 ids=np.asarray(ids,dtype=np.int64);scores=dots(keys[ids],query)+log_factors
 return normalize(np.concatenate((scores,local_scores)),np.concatenate((values[ids],local_values)))

def xbox(keys,uniforms):
 lifted=np.column_stack((keys,-np.log(uniforms)));norm2=np.sum(lifted*lifted,axis=1);radius2=float(norm2.max())
 geometry=(np.column_stack((lifted,np.sqrt(np.maximum(0,radius2-norm2))))/np.sqrt(radius2)).astype(np.float32)
 assert np.isfinite(geometry).all()
 return np.ascontiguousarray(geometry),radius2

def stable(low,mid):return np.array_equal(np.sort(low),np.sort(mid))
def deterministic_rng(case_id,offset):
 raw=hashlib.sha256((case_id+':'+str(offset)).encode()).digest()
 return np.random.default_rng(np.frombuffer(raw[:16],dtype='<u4'))
