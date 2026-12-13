"""Independent NumPy-only recomputation of saved retrieval outcomes and work."""
from pathlib import Path
import gzip,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def load_packed(path):return json.loads(gzip.decompress(path.read_bytes()))
def dot(k,q):return (k*q[None,:]).sum(axis=1)
def average(logweights,values):
 weights=np.exp(logweights-max(logweights));denominator=sum(float(w) for w in weights)
 return sum((float(w)*v for w,v in zip(weights,values)),np.zeros(values.shape[1]))/denominator

def rng(case_id,offset):
 digest=hashlib.sha256((case_id+':'+str(offset)).encode()).digest()
 return np.random.default_rng(np.frombuffer(digest[:16],dtype='<u4'))

def verify():
 out=ROOT/'results/unit-radius';records=load_packed(out/'records.json.gz');calls=load_packed(out/'calls.json.gz');contexts=json.loads((out/'contexts.json').read_text());builds=json.loads((out/'builds.json').read_text())
 assert len(records)==3072 and len(calls)==12288 and len(contexts)==256 and len(builds)==256
 cohort=json.loads((ROOT/'inputs/cohort.json').read_text());document_index={d['id']:i for i,d in enumerate(cohort['documents'])};context_byid={c['id']:c for c in contexts};build_byid={b['index']:b for b in builds};call_byid={c['id']:c for c in calls};cache={};arrays={};uniforms={};max_error=0.;max_distance_drift=0.;flat_boundary_ambiguous=0
 for prefix in (1024,2048):
  data=np.load(ROOT/'inputs'/f'prefix-{prefix}.npz');arrays[prefix]={name:data[name] for name in ('q','k','v')};uniforms[prefix]=np.load(ROOT/'inputs'/f'uniforms-{prefix}.npz')['u']
 for c in contexts:
  prefix=c['prefix'];di=document_index[c['document']];li=(0,23).index(c['layer']);hi=(0,7).index(c['head']);qi=(0,8,16,24).index(c['query_offset']);data=arrays[prefix]
  q=data['q'][di,li,hi,qi].astype(float)/8;k=data['k'][di,li,hi].astype(float);v=data['v'][di,li,hi].astype(float);position=prefix+c['query_offset']
  nonlocal_ids=np.arange(1,prefix-64);local_ids=np.array([0,*range(prefix-64,position+1)])
  assert len(set(local_ids)&set(nonlocal_ids))==0 and sorted([*local_ids,*nonlocal_ids])==list(range(position+1))
  target=average(dot(k[:position+1],q),v[:position+1]);vmax=max(np.sqrt((v[:position+1]*v[:position+1]).sum(axis=1)))
  assert np.allclose(target,c['target'],atol=2e-10,rtol=2e-10);assert abs(vmax-c['vmax'])<1e-10
  cache[c['id']]=(q,k[nonlocal_ids],v[nonlocal_ids],dot(k[local_ids],q),v[local_ids],target,vmax,di,li,hi)
 for ordinal,case in enumerate(records):
  c=context_byid[case['context']];q,k,v,local_scores,local_values,target,vmax,di,li,hi=cache[c['id']];prefix=c['prefix'];B=case['budget'];u=uniforms[prefix][di,li,hi,case['seed']];n=len(k)
  expected_u=1-np.random.default_rng(np.random.SeedSequence([20261218,di,prefix,c['layer'],c['head'],case['seed']])).random(n);assert np.array_equal(u,expected_u)
  scores=dot(k,q);priorities=scores-np.log(u);truth=sorted(range(n),key=lambda i:(-priorities[i],i))[:B]
  lifted=np.column_stack((k,-np.log(u)));squares=(lifted*lifted).sum(axis=1);rho=max(squares);geometry=(np.column_stack((lifted,np.sqrt(np.maximum(0,rho-squares))))/np.sqrt(rho)).astype('float32');query=(np.array([*q,1.,0.],dtype='float64')/np.sqrt(rho)).astype('float32')
  build=build_byid[case['index']];assert hashlib.sha256(geometry.tobytes()).hexdigest()==build['geometry_sha256']
  d2=((geometry.astype(float)-query.astype(float))**2).sum(axis=1)
  flat=case['native_flat_ids'];native_dist=np.array(case['native_flat_squared_distances']);drift=float(np.max(np.abs(d2[flat]-native_dist)));assert drift<=.001;max_distance_drift=max(max_distance_drift,drift)
  outside=np.setdiff1d(np.arange(n),flat);boundary=float(max(d2[flat])-min(d2[outside]));assert boundary<=.002
  if boundary>0:flat_boundary_ambiguous+=1
  bylabel={}
  for call in calls[ordinal*4:ordinal*4+4]:
   assert call['case']==case['id'];ids=call['ids'];assert len(ids)==B and len(set(ids))==B and min(ids)>=0 and max(ids)<n
   assert isinstance(call['ndis'],int) and call['ndis']>0 and call['returned']==B
   drift=float(np.max(np.abs(d2[ids]-np.array(call['squared_distances']))));assert drift<=.001;max_distance_drift=max(max_distance_drift,drift);bylabel[call['label']]=call
  L=max(16,B);M=max(64,2*B);H=max(256,4*B);low,mid,high=[bylabel[x] for x in ('low','mid','high')]
  is_stable=set(low['ids'])==set(mid['ids']);assert is_stable==case['stable'];selected=mid if is_stable else high
  assert bylabel['matched-width']['ef']==L+M+(0 if is_stable else H)
  assert [low['ef'],mid['ef'],high['ef']]==[L,M,H]
  assert case['false_stable_native_flat']==(is_stable and set(mid['ids'])!=set(flat))
  assert case['false_stable_float64']==(is_stable and set(mid['ids'])!=set(truth))
  assert case['native_flat_float64_set_disagreement']==(set(flat)!=set(truth))
  for arm in case['arms']:
   name=arm['arm'];ids=arm['ids'];assert len(ids)==B and len(set(ids))==B
   if name not in ('exact-topk','topk-uniform','uniform'):
    if name=='priority-reference':expected_ids=truth;expected_ndis=n;expected_calls=[];source_kind='exhaustive-dot-products';charge=B
    elif name=='faiss-flat':expected_ids=flat;expected_ndis=n;expected_calls=[];source_kind='known-flat-scan';charge=B
    elif name=='stability':
     expected_ids=selected['ids'];active=[low,mid]+([] if is_stable else [high]);expected_ndis=sum(a['ndis'] for a in active);expected_calls=[a['id'] for a in active];source_kind='sum-native-counters';charge=B*len(active)
    else:
     call=bylabel['matched-width' if name=='matched-width' else name.replace('hnsw-','')];expected_ids=call['ids'];expected_ndis=call['ndis'];expected_calls=[call['id']];source_kind='native-counter';charge=B
    sorted_ids=sorted(expected_ids,key=lambda i:(-priorities[i],i));assert ids==sorted_ids
    threshold=float(priorities[sorted_ids[-1]]);assert abs(threshold-arm['threshold_log_priority'])<1e-10
    sampled=np.array(sorted_ids[:-1]);weights=np.maximum(scores[sampled],threshold)
    prediction=average(np.concatenate((weights,local_scores)),np.concatenate((v[sampled],local_values)))
    assert arm['priority_recall_float64']==len(set(ids)&set(truth))/B
    assert arm['priority_recall_native_flat']==len(set(ids)&set(flat))/B
   else:
    raw_order=sorted(range(n),key=lambda i:(-scores[i],i))
    if name=='exact-topk':expected_ids=raw_order[:B];factors=0.;expected_ndis=n;source_kind='exhaustive-raw-dot-products'
    elif name=='topk-uniform':
     head=raw_order[:B//2];head_set=set(head);remaining=np.array([i for i in range(n) if i not in head_set]);tail=rng(case['id'],0).choice(remaining,B//2,replace=False).tolist();expected_ids=head+tail;factors=np.array([0.]*(B//2)+[np.log((n-B//2)/(B//2))]*(B//2));expected_ndis=n+B//2;source_kind='exhaustive-head-plus-sampled-dot-products'
    else:expected_ids=rng(case['id'],1).choice(n,B,replace=False).tolist();factors=np.log(n/B);expected_ndis=B;source_kind='selected-dot-products'
    assert ids==expected_ids;prediction=average(np.concatenate((scores[ids]+factors,local_scores)),np.concatenate((v[ids],local_values)));expected_calls=[];charge=B
    assert arm['priority_recall_float64'] is None and arm['priority_recall_native_flat'] is None
   error=float(np.max(np.abs(prediction-np.array(arm['prediction']))));max_error=max(max_error,error);assert error<2e-10
   err2=float(np.sum((prediction-target)**2));assert np.isclose(err2,arm['error_norm2'],atol=1e-10,rtol=1e-9);assert np.isclose(np.sqrt(err2)/vmax,arm['normalized_error'],atol=1e-10,rtol=1e-9)
   assert arm['ndis']==expected_ndis and arm['returned_key_charge']==charge and arm['rerank_dot_products']==charge and arm['call_ids']==expected_calls and arm['distance_count_source']==source_kind
  if ordinal%128==0:print('checked',ordinal+1,3072,flush=True)
 report={'cases':len(records),'contexts':len(contexts),'native_calls_composed':len(calls),'arm_vectors_checked':len(records)*10,'max_prediction_difference':max_error,'max_native_squared_distance_drift':max_distance_drift,'native_flat_boundary_ambiguities_within_registered_tolerance':flat_boundary_ambiguous,'status':'independently_checked','counter_scope':'Native observations validated for identity/composition; not an independent hardware profiler'}
 (out/'independent-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':verify()
