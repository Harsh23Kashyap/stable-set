from pathlib import Path
import gzip,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
out=ROOT/'website';(out/'cases').mkdir(parents=True,exist_ok=True)
load=lambda name:json.loads(gzip.decompress((ROOT/'results/unit-radius'/name).read_bytes()))
records=load('records.json.gz');calls=load('calls.json.gz');contexts=json.loads((ROOT/'results/unit-radius/contexts.json').read_text());summary=json.loads((ROOT/'results/unit-radius/summary.json').read_text())
index=[]
arrays={p:np.load(ROOT/f'inputs/prefix-{p}.npz') for p in (1024,2048)}
uniforms={p:np.load(ROOT/f'inputs/uniforms-{p}.npz')['u'] for p in (1024,2048)}
documents=json.loads((ROOT/'inputs/cohort.json').read_text())['documents']
doc_index={d['id']:i for i,d in enumerate(documents)}
for c in contexts:
 rows=[r for r in records if r['context']==c['id']]
 di=doc_index[c['document']];li=(0,23).index(c['layer']);hi=(0,7).index(c['head']);qi=(0,8,16,24).index(c['query_offset']);prefix=c['prefix'];data=arrays[prefix]
 q=data['q'][di,li,hi,qi].astype(float)/8;k=data['k'][di,li,hi].astype(float)[1:prefix-64]
 for r in rows:
  priorities=np.einsum('ij,j->i',k,q,optimize=False)-np.log(uniforms[prefix][di,li,hi,r['seed']]);order=np.lexsort((np.arange(len(k)),-priorities));rank=np.empty(len(k),dtype=int);rank[order]=np.arange(len(k));r['priority_rank']=rank.tolist()
 callids={i for r in rows for a in r['arms'] for i in a['call_ids']}
 payload={'context':c,'records':rows,'calls':[calls[i] for i in sorted(callids)]}
 (out/'cases'/f"{c['id']}.json").write_text(json.dumps(payload,separators=(',',':'))+'\n')
 index.append({k:c[k] for k in ('id','document','book','prefix','layer','head','query_offset')}|{'false_stable':sum(r['false_stable_native_flat'] for r in rows)})
counter=next(r for r in records if r['false_stable_native_flat'])
(out/'study.json').write_text(json.dumps({'contexts':index,'summary':summary,'default_context':counter['context'],'default_case':counter['id'],'case_count':len(records),'source':'results/unit-radius','research_revision':'36e711c'},separators=(',',':'))+'\n')
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
(ROOT/'WEBSITE_RELEASE.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(len(index),'context bundles;',len(manifest),'runtime files;',max(p.stat().st_size for p in (out/'cases').glob('*')),'max case bytes')
