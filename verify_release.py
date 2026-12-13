from pathlib import Path
import gzip,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
for p,h in json.loads((ROOT/'EVIDENCE_SEAL.json').read_text()).items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
manifest=json.loads((ROOT/'WEBSITE_RELEASE.json').read_text());assert set(manifest)=={str(p.relative_to(ROOT)) for p in (ROOT/'website').rglob('*') if p.is_file()}
for p,h in manifest.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
load=lambda n:json.loads(gzip.decompress((ROOT/'results/unit-radius'/n).read_bytes()))
source={r['id']:r for r in load('records.json.gz')};calls=load('calls.json.gz');contexts=json.loads((ROOT/'results/unit-radius/contexts.json').read_text());index=json.loads((ROOT/'website/study.json').read_text());assert index['summary']==json.loads((ROOT/'results/unit-radius/summary.json').read_text());assert index['case_count']==len(source)==3072
cohort=json.loads((ROOT/'inputs/cohort.json').read_text());docs={d['id']:i for i,d in enumerate(cohort['documents'])};arrays={p:np.load(ROOT/f'inputs/prefix-{p}.npz') for p in (1024,2048)};uniforms={p:np.load(ROOT/f'inputs/uniforms-{p}.npz')['u'] for p in arrays}
count=0
for c in contexts:
 p=json.loads((ROOT/'website/cases'/f"{c['id']}.json").read_text());assert p['context']==c
 expected=[r for r in source.values() if r['context']==c['id']];assert len(p['records'])==len(expected)==12
 di=docs[c['document']];li=(0,23).index(c['layer']);hi=(0,7).index(c['head']);qi=(0,8,16,24).index(c['query_offset']);prefix=c['prefix'];data=arrays[prefix];q=data['q'][di,li,hi,qi].astype(float)/8;k=data['k'][di,li,hi].astype(float)[1:prefix-64]
 for row,original in zip(p['records'],expected):
  rank=row.pop('priority_rank');assert row==original
  scores=(k*q).sum(axis=1)-np.log(uniforms[prefix][di,li,hi,row['seed']]);order=sorted(range(len(k)),key=lambda i:(-scores[i],i));inverse=[0]*len(k)
  for position,key in enumerate(order):inverse[key]=position
  assert rank==inverse;count+=1
 ids={i for r in expected for a in r['arms'] for i in a['call_ids']};assert p['calls']==[calls[i] for i in sorted(ids)]
assert count==3072 and {c['id'] for c in index['contexts']}=={c['id'] for c in contexts}
print('Science seals,',len(manifest),'runtime files, all3072 case projections/ranks and all12288 native calls verified')
