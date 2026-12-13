"""Stage pinned assets around the original extractor without editing frozen code."""
import argparse,hashlib,json,shutil,subprocess,sys,tempfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--assets-only',action='store_true');args=parser.parse_args()
acq=json.loads((ROOT/'sources/model-acquisition.json').read_text());cohort=json.loads((ROOT/'inputs/cohort.json').read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def acquire(url,path,digest,cache=None):
 path.parent.mkdir(parents=True,exist_ok=True)
 if cache and cache.exists() and sha(cache)==digest:shutil.copyfile(cache,path)
 else:
  with urllib.request.urlopen(url,timeout=120) as response,path.open('wb') as handle:shutil.copyfileobj(response,handle)
 assert sha(path)==digest,f'Pinned asset changed: {url}'
with tempfile.TemporaryDirectory(prefix='stable-set-inputs-') as directory:
 stage=Path(directory)/'project';(stage/'analysis').mkdir(parents=True);(stage/'inputs').mkdir();(stage/'sources').mkdir()
 shutil.copyfile(ROOT/'analysis/prepare_inputs.py',stage/'analysis/prepare_inputs.py');shutil.copyfile(ROOT/'sources/model-acquisition.json',stage/'sources/model-acquisition.json')
 for name,digest in acq['files'].items():
  filename=Path(name).name;url=f"https://huggingface.co/{acq['model']}/resolve/{acq['revision']}/{filename}";acquire(url,stage/name,digest,ROOT/name)
 bookroot=Path(directory)/'raaz-dwivedi/inputs';bookroot.mkdir(parents=True)
 for book in cohort['books']:acquire(book['url'],bookroot/'books'/f"{book['name']}.txt",book['sha256'],ROOT/'inputs/books'/f"{book['name']}.txt")
 (bookroot/'acquisition.json').write_text(json.dumps({'books':cohort['books']}))
 if args.assets_only:print('All pinned model/book assets verified; no inference performed');sys.exit(0)
 subprocess.run([sys.executable,str(stage/'analysis/prepare_inputs.py')],check=True)
 import numpy as np
 for prefix in (1024,2048):
  expected=np.load(ROOT/f'inputs/prefix-{prefix}.npz');actual=np.load(stage/f'inputs/prefix-{prefix}.npz');assert set(expected.files)==set(actual.files)
  for key in expected.files:assert np.array_equal(expected[key],actual[key]),(prefix,key)
 generated=json.loads((stage/'inputs/cohort.json').read_text());assert generated['documents']==cohort['documents'];assert generated['native_parity']==cohort['native_parity']
 print('Fresh native arrays, document cohort and parity records equal saved inputs')
