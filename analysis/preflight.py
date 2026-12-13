"""Small non-study probability/geometry checks; FAISS only, never Torch."""
from decimal import Decimal,localcontext
import json
import faiss
import numpy as np
from sampling import dots,priority_ids,estimate_priority,xbox
faiss.omp_set_num_threads(1)
w=np.array([1.,2.,4.,8.]);keys=np.log(w)[:,None];q=np.array([1.]);u=np.array([.5,.25,1.,.75]);v=np.array([[1.,-1.],[2.,0.],[0.,2.],[-1.,3.]]);ls=np.log(np.array([3.]));lv=np.array([[2.,-2.]])
pred,ids,threshold=estimate_priority(q,keys,v,u,[3,1,2],ls,lv)
with localcontext() as context:
 context.prec=60
 expected=np.array([float((Decimal(8)*Decimal(-1)+Decimal(4)*Decimal(2)+Decimal(3)*Decimal(2))/Decimal(15)),float((Decimal(8)*Decimal(3)+Decimal(4)*Decimal(0)+Decimal(3)*Decimal(-2))/Decimal(15))])
assert ids.tolist()==[3,1,2] and np.max(np.abs(pred-expected))<1e-12
rng=np.random.default_rng(91821);max_drift=0.;queries=0
for d in (2,4,8):
 k=rng.normal(size=(80,d));u=1-rng.random(80);geometry,rho=xbox(k,u);flat=faiss.IndexFlatL2(d+2);flat.add(geometry);h=faiss.IndexHNSWFlat(d+2,8);h.hnsw.efConstruction=80;h.add(geometry)
 for j in range(4):
  q=rng.normal(size=d);query=(np.array([*q,1.,0.],dtype='float64')/np.sqrt(rho)).astype('float32')[None,:];d2,labels=flat.search(query,8);expected=np.lexsort((np.arange(80),-(dots(k,q)-np.log(u))))[:8];assert set(labels[0])==set(expected)
  exact=((geometry.astype(float)-query[0].astype(float))**2).sum(1);drift=float(np.max(np.abs(d2[0]-exact[labels[0]])));max_drift=max(max_drift,drift);assert drift<.001
  faiss.cvar.hnsw_stats.reset();h.search(query,8);assert faiss.cvar.hnsw_stats.ndis>0;queries+=1
print(json.dumps({'decimal_weighting_controls':1,'native_flat_and_hnsw_geometry_queries':queries,'max_squared_distance_drift':max_drift,'faiss':faiss.__version__,'torch_imported':False},indent=2))
