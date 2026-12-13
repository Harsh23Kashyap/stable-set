from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for prefix in (1024,2048):
 n=prefix-65;u=np.empty((8,2,2,4,n),dtype=np.float64)
 for doc in range(8):
  for li,layer in enumerate((0,23)):
   for hi,head in enumerate((0,7)):
    for seed in range(4):u[doc,li,hi,seed]=1-np.random.default_rng(np.random.SeedSequence([20261218,doc,prefix,layer,head,seed])).random(n)
 assert np.all((u>0)&(u<=1));np.savez_compressed(ROOT/'inputs'/f'uniforms-{prefix}.npz',u=u)
files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'inputs').iterdir()) if p.is_file()}
(ROOT/'INPUT_FREEZE.json').write_text(json.dumps({'model_revision':'060db6499f32faf8b98477b0a26969ef7d8b9987','files':files,'state':'frozen_before_attention_approximation_scoring'},indent=2)+'\n')
print('Prepared preprocessing uniforms and froze',len(files),'input files')
