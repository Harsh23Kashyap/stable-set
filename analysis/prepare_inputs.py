"""Torch-only native activation extraction; FAISS must not be imported here."""
from pathlib import Path
import hashlib,json,re
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb,repeat_kv
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'raaz-dwivedi'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 torch.set_num_threads(2);torch.manual_seed(0)
 checkpoint=ROOT/'sources/model';acq=json.loads((ROOT/'sources/model-acquisition.json').read_text())
 for path,digest in acq['files'].items():assert sha(ROOT/path)==digest,path
 tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
 docs=[];chunks=[];book_sources=json.loads((SOURCE/'inputs/acquisition.json').read_text())['books']
 for book in ('alice','sherlock'):
  path=SOURCE/'inputs/books'/f'{book}.txt';record=next(b for b in book_sources if b['name']==book);assert sha(path)==record['sha256']
  text=path.read_text(encoding='utf-8-sig');start=re.search(r'\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*',text);end=re.search(r'\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',text);assert start and end
  tokens=tokenizer.encode(text[start.end():end.start()],add_special_tokens=False)
  blocks=[tokens[i:i+2080] for i in range(0,len(tokens)-2079,2080)]
  ranked=sorted(enumerate(blocks),key=lambda row:hashlib.sha256(np.array(row[1],dtype='<i8').tobytes()).hexdigest())[:4]
  for block,ids in ranked:
   digest=hashlib.sha256(np.array(ids,dtype='<i8').tobytes()).hexdigest();docs.append({'id':f'{book}-{block:04d}','book':book,'block':block,'token_sha256':digest,'preview':tokenizer.decode(ids[:40])});chunks.append(ids)
 assert len(docs)==8
 model=AutoModel.from_pretrained(checkpoint,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
 assert model.config.num_hidden_layers==24 and model.config.num_attention_heads==14 and model.config.num_key_value_heads==2
 parity=[]
 for prefix in (1024,2048):
  rows={name:[] for name in ('q','k','v')};positions=np.array([prefix+i for i in (0,8,16,24)])
  for di,ids in enumerate(chunks):
   input_ids=torch.tensor([ids[:prefix+32]]);length=input_ids.shape[1];position_ids=torch.arange(length)[None,:]
   with torch.inference_mode():
    outputs=model(input_ids,output_hidden_states=True,use_cache=False)
    per_layer={name:[] for name in rows}
    for layer_idx in (0,23):
     block=model.layers[layer_idx];hidden=block.input_layernorm(outputs.hidden_states[layer_idx]);attn=block.self_attn
     q=attn.q_proj(hidden).view(1,length,14,64).transpose(1,2);k=attn.k_proj(hidden).view(1,length,2,64).transpose(1,2);v=attn.v_proj(hidden).view(1,length,2,64).transpose(1,2)
     cos,sin=model.rotary_emb(hidden,position_ids);q,k=apply_rotary_pos_emb(q,k,cos,sin)
     selected=q[:,:,positions];keys=repeat_kv(k,7);values=repeat_kv(v,7)
     scores=(selected@keys.transpose(-1,-2))/8
     mask=torch.arange(length)[None,:]>torch.tensor(positions)[:,None]
     scores=scores.masked_fill(mask[None,None,:,:],torch.finfo(torch.float32).min)
     weights=torch.softmax(scores,dim=-1);manual=(weights@values).transpose(1,2).reshape(1,4,896);manual=attn.o_proj(manual)
     causal=torch.full((length,length),torch.finfo(torch.float32).min).triu(1)[None,None,:,:]
     native=attn(hidden,position_embeddings=(cos,sin),attention_mask=causal)[0][:,positions]
     error=float((manual-native).abs().max());assert error<=2e-4,(prefix,di,layer_idx,error)
     parity.append({'document':docs[di]['id'],'prefix':prefix,'layer':layer_idx,'manual_native_output_max_abs_difference':error})
     per_layer['q'].append(q[0,[0,7]][:,positions].numpy().copy());per_layer['k'].append(k[0,[0,1]].numpy().copy());per_layer['v'].append(v[0,[0,1]].numpy().copy())
    for name in rows:rows[name].append(np.stack(per_layer[name]))
   print('extracted',prefix,di+1,8,docs[di]['id'],flush=True)
  np.savez_compressed(ROOT/'inputs'/f'prefix-{prefix}.npz',**{name:np.stack(values) for name,values in rows.items()},positions=positions,input_ids=np.array([ids[:prefix+32] for ids in chunks],dtype=np.int64))
 manifest={'model':acq['model'],'revision':acq['revision'],'license':'Apache2','documents':docs,'prefixes':[1024,2048],'layers':[0,23],'heads':[0,7],'query_offsets':[0,8,16,24],'head_dim':64,'gqa_mapping':{'0':0,'7':1},'recent_prefill_tokens':64,'exact_sink_tokens':1,'native_dtype':'float32','scoring_dtype':'float64','native_parity':parity,'torch':torch.__version__,'files':{f'prefix-{p}.npz':sha(ROOT/'inputs'/f'prefix-{p}.npz') for p in (1024,2048)},'books':book_sources}
 (ROOT/'inputs/cohort.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('Input preparation complete; approximation scoring not performed',flush=True)
if __name__=='__main__':main()
