"""FAISS-only native search run. Torch is isolated to input preparation."""
from pathlib import Path
import gzip,hashlib,json
import faiss
import numpy as np
from sampling import dots,order,normalize,estimate_priority,estimate_subset,xbox,stable,deterministic_rng
ROOT=Path(__file__).resolve().parents[1]

def packed(path,value):path.write_bytes(gzip.compress(json.dumps(value,separators=(',',':')).encode(),mtime=0))

def run():
 faiss.omp_set_num_threads(1)
 for name,h in json.loads((ROOT/'INPUT_FREEZE.json').read_text())['files'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
 out=ROOT/'results/unit-radius';out.mkdir(parents=True,exist_ok=False)
 cohort=json.loads((ROOT/'inputs/cohort.json').read_text());contexts=[];records=[];builds=[];calls=[];index_ordinal=0
 for prefix in (1024,2048):
  source=np.load(ROOT/'inputs'/f'prefix-{prefix}.npz');data={key:source[key] for key in ('q','k','v')};uniforms=np.load(ROOT/'inputs'/f'uniforms-{prefix}.npz')['u'];n=prefix-65
  for doc,document in enumerate(cohort['documents']):
   for li,layer in enumerate((0,23)):
    for hi,head in enumerate((0,7)):
     keys_full=data['k'][doc,li,hi].astype(np.float64);values_full=data['v'][doc,li,hi].astype(np.float64);queries=data['q'][doc,li,hi].astype(np.float64)/8
     keys=keys_full[1:prefix-64];values=values_full[1:prefix-64]
     local_cache=[];targets=[];vmaxs=[]
     for qi,offset in enumerate((0,8,16,24)):
      position=prefix+offset;local_ids=np.concatenate(([0],np.arange(prefix-64,position+1)));ls=dots(keys_full[local_ids],queries[qi]);lv=values_full[local_ids]
      target=normalize(dots(keys_full[:position+1],queries[qi]),values_full[:position+1]);vmax=float(np.sqrt(np.sum(values_full[:position+1]**2,axis=1)).max())
      context_id=f"{document['id']}-p{prefix}-l{layer}-h{head}-q{offset}"
      contexts.append({'id':context_id,'document':document['id'],'book':document['book'],'prefix':prefix,'layer':layer,'head':head,'query_offset':offset,'query_position':position,'nonlocal_keys':n,'local_keys':len(local_ids),'target':target.tolist(),'vmax':vmax,'target_norm2':float(np.sum(target*target))})
      local_cache.append((ls,lv));targets.append(target);vmaxs.append(vmax)
     for seed in range(4):
      u=uniforms[doc,li,hi,seed];geometry,radius2=xbox(keys,u);idx=faiss.IndexHNSWFlat(66,8);idx.hnsw.efConstruction=80;native_seed=20261218+index_ordinal;idx.hnsw.rng=faiss.RandomGenerator(native_seed);idx.add(geometry)
      flat=faiss.IndexFlatL2(66);flat.add(geometry)
      builds.append({'index':index_ordinal,'document':document['id'],'prefix':prefix,'layer':layer,'head':head,'seed':seed,'native_seed':native_seed,'n':n,'M':8,'efConstruction':80,'dimension':66,'radius2':radius2,'geometry_sha256':hashlib.sha256(geometry.tobytes()).hexdigest(),'native_index_sha256':hashlib.sha256(faiss.serialize_index(idx).tobytes()).hexdigest()})
      for qi,offset in enumerate((0,8,16,24)):
       context_id=f"{document['id']}-p{prefix}-l{layer}-h{head}-q{offset}";q=queries[qi];local_scores,local_values=local_cache[qi];target=targets[qi];vmax=vmaxs[qi];full_scores=dots(keys,q);full_priority=full_scores-np.log(u)
       qbox=(np.array([*q,1.,0.],dtype=np.float64)/np.sqrt(radius2)).astype(np.float32)[None,:]
       for budget in (16,64,128):
        case_id=f'{context_id}-s{seed}-b{budget}';L=max(16,budget);M=max(64,2*budget);H=max(256,4*budget)
        case_calls=[]
        def search(width,label):
         idx.hnsw.efSearch=int(width);faiss.cvar.hnsw_stats.reset();dist,labels=idx.search(qbox,budget);ndis=int(faiss.cvar.hnsw_stats.ndis);ids=labels[0]
         assert ndis>0 and len(set(ids.tolist()))==budget and np.all((ids>=0)&(ids<n))
         call={'id':len(calls),'case':case_id,'label':label,'ef':int(width),'ndis':ndis,'returned':budget,'ids':ids.tolist(),'squared_distances':dist[0].tolist(),'distance_count_source':'faiss.cvar.hnsw_stats.ndis'};calls.append(call);case_calls.append(call)
         return call
        low=search(L,'low');mid=search(M,'mid');high=search(H,'high');is_stable=stable(low['ids'],mid['ids']);selected=mid if is_stable else high
        matched=search(L+M+(0 if is_stable else H),'matched-width')
        flat_distances,flat_labels=flat.search(qbox,budget);flat_ids=flat_labels[0];assert len(set(flat_ids.tolist()))==budget and np.all(flat_ids>=0)
        true_ids=order(full_priority)[:budget];arm_rows=[]
        def add(name,prediction,ids,ndis,returned,threshold=None,call_ids=None,cost_source='native-counter'):
         err2=float(np.sum((prediction-target)**2));arm_rows.append({'arm':name,'prediction':prediction.tolist(),'ids':np.asarray(ids,dtype=np.int64).tolist(),'normalized_error':float(np.sqrt(err2)/vmax),'error_norm2':err2,'ndis':int(ndis),'returned_key_charge':int(returned),'rerank_dot_products':int(returned),'threshold_log_priority':threshold,'call_ids':call_ids or [],'distance_count_source':cost_source,'priority_recall_float64':len(set(ids)&set(true_ids))/budget if name not in ('exact-topk','topk-uniform','uniform') else None,'priority_recall_native_flat':len(set(ids)&set(flat_ids))/budget if name not in ('exact-topk','topk-uniform','uniform') else None})
        for name,ids,nd,charge,ids_calls,source_kind in [('priority-reference',true_ids,n,budget,[],'exhaustive-dot-products'),('faiss-flat',flat_ids,n,budget,[],'known-flat-scan'),('hnsw-low',low['ids'],low['ndis'],budget,[low['id']],'native-counter'),('hnsw-mid',mid['ids'],mid['ndis'],budget,[mid['id']],'native-counter'),('hnsw-high',high['ids'],high['ndis'],budget,[high['id']],'native-counter'),('stability',selected['ids'],low['ndis']+mid['ndis']+(0 if is_stable else high['ndis']),budget*(2 if is_stable else 3),[low['id'],mid['id']]+([] if is_stable else [high['id']]),'sum-native-counters'),('matched-width',matched['ids'],matched['ndis'],budget,[matched['id']],'native-counter')]:
         prediction,sorted_ids,threshold=estimate_priority(q,keys,values,u,ids,local_scores,local_values);add(name,prediction,sorted_ids,nd,charge,threshold,ids_calls,source_kind)
        raw_top=order(full_scores)[:budget];prediction=estimate_subset(q,keys,values,raw_top,0.,local_scores,local_values);add('exact-topk',prediction,raw_top,n,budget,cost_source='exhaustive-raw-dot-products')
        head_ids=order(full_scores)[:budget//2];remaining=np.setdiff1d(np.arange(n),head_ids,assume_unique=True);tail=deterministic_rng(case_id,0).choice(remaining,budget//2,replace=False);mixed=np.concatenate((head_ids,tail));factors=np.concatenate((np.zeros(budget//2),np.full(budget//2,np.log(len(remaining)/(budget//2)))))
        prediction=estimate_subset(q,keys,values,mixed,factors,local_scores,local_values);add('topk-uniform',prediction,mixed,n+budget//2,budget,cost_source='exhaustive-head-plus-sampled-dot-products')
        uniform_ids=deterministic_rng(case_id,1).choice(n,budget,replace=False);prediction=estimate_subset(q,keys,values,uniform_ids,np.log(n/budget),local_scores,local_values);add('uniform',prediction,uniform_ids,budget,budget,cost_source='selected-dot-products')
        assert all(np.isfinite(row['prediction']).all() for row in arm_rows)
        records.append({'id':case_id,'context':context_id,'document':document['id'],'prefix':prefix,'layer':layer,'head':head,'query_offset':offset,'seed':seed,'budget':budget,'index':index_ordinal,'stable':is_stable,'false_stable_native_flat':bool(is_stable and set(mid['ids'])!=set(flat_ids)),'false_stable_float64':bool(is_stable and set(mid['ids'])!=set(true_ids)),'native_flat_float64_set_disagreement':set(flat_ids)!=set(true_ids),'native_flat_ids':flat_ids.tolist(),'native_flat_squared_distances':flat_distances[0].tolist(),'arms':arm_rows})
      index_ordinal+=1;print('indexes',index_ordinal,256,'sample cases',len(records),flush=True)
 packed(out/'records.json.gz',records);packed(out/'calls.json.gz',calls)
 (out/'contexts.json').write_text(json.dumps(contexts,separators=(',',':'))+'\n');(out/'builds.json').write_text(json.dumps(builds,separators=(',',':'))+'\n')
 (out/'COMPLETE.json').write_text(json.dumps({'contexts':len(contexts),'cases':len(records),'calls':len(calls),'indexes':len(builds),'faiss':faiss.__version__,'omp_threads':1,'state':'terminal'})+'\n')
if __name__=='__main__':run()
