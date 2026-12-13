"""Registered document-cluster analysis of validated saved outcomes."""
from pathlib import Path
import gzip,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'results/unit-radius'
assert json.loads((out/'independent-check.json').read_text())['status']=='independently_checked'
rows=json.loads(gzip.decompress((out/'records.json.gz').read_bytes()))
docs=sorted({r['document'] for r in rows})
def summary(selected):
 arms={name:[next(a for a in r['arms'] if a['arm']==name) for r in selected] for name in [a['arm'] for a in selected[0]['arms']]}
 diff=np.array([a['normalized_error']-b['normalized_error'] for a,b in zip(arms['stability'],arms['hnsw-high'])])
 clusters=np.array([np.mean([v for v,r in zip(diff,selected) if r['document']==d]) for d in docs])
 rng=np.random.default_rng(20261219);draws=clusters[rng.integers(0,len(docs),(10000,len(docs)))].mean(axis=1)
 return {'cases':len(selected),'document_clusters':len(docs),'candidate_minus_high_normalized_error':float(diff.mean()),'document_bootstrap_95_interval':np.quantile(draws,[.025,.975]).tolist(),'stable_stops':sum(r['stable'] for r in selected),'false_stable_native_flat':sum(r['false_stable_native_flat'] for r in selected),'false_stable_float64':sum(r['false_stable_float64'] for r in selected),'harmful_stable_at_point_1':sum(r['stable'] and a['normalized_error']>.1 and b['normalized_error']<=.1 for r,a,b in zip(selected,arms['stability'],arms['hnsw-high'])),'native_flat_float64_membership_disagreements':sum(r['native_flat_float64_set_disagreement'] for r in selected),'candidate_to_high_total_distance_count_ratio':sum(a['ndis'] for a in arms['stability'])/sum(a['ndis'] for a in arms['hnsw-high']),'candidate_to_matched_total_distance_count_ratio':sum(a['ndis'] for a in arms['stability'])/sum(a['ndis'] for a in arms['matched-width']),'arms':{name:{'mean_normalized_error':float(np.mean([a['normalized_error'] for a in aa])),'errors_above_point_1':sum(a['normalized_error']>.1 for a in aa),'total_distance_count':sum(a['ndis'] for a in aa),'total_returned_key_charge':sum(a['returned_key_charge'] for a in aa)} for name,aa in arms.items()}}
result={'scope':'Eight authored/hash-selected book passages; native Qwen0.5B projections; no downstream task or measured latency claim','all':summary(rows),'by_budget':{str(b):summary([r for r in rows if r['budget']==b]) for b in (16,64,128)}}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result['all'].items() if k!='arms'},indent=2))
