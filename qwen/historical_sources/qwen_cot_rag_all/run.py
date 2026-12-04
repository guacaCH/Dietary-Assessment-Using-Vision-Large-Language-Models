import sys,os,time,copy
from pathlib import Path
from datetime import datetime,timezone
from common import *
def main(root,mock=False):
 if not mock:
  verify()
  import torch,transformers
  from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
  from PIL import Image,ImageOps
  assert torch.cuda.is_available(),'GPU job required'
  model_path=Path.home()/'diabetes-food/models/Qwen3.8-27B'
  processor=AutoProcessor.from_pretrained(str(model_path),local_files_only=True,use_fast=True,size={'shortest_edge':200704,'longest_edge':1003520})
  model=Qwen3_5ForConditionalGeneration.from_pretrained(str(model_path),local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
  stop=model.generation_config.eos_token_id;stop=set(stop if isinstance(stop,list) else [stop])
  software=dict(torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0))
 else:software={'mock':True}
 for t in trials():
  dest=root/t['folder']/t['condition'];cfg=dest/'_details/run_config.json'
  if not cfg.exists():
   save(cfg,dict(model='Qwen/Qwen3.8-27B',model_revision=load(HERE/'data/provenance.json')['model_revision'],
    experiment_version='all_four_cot_rag_v1',task=t['task'],condition=t['condition'],expected_cases=t['expected_cases'],
    max_new_tokens=4096,max_new_tokens_stage1_of_multistage=1024 if t['strategy']=='least_to_most' else None,
    do_sample=False,enable_thinking=False,retrieval_used=True,reference_weights_provided=False if t['task']=='image' else 'Only quantities in question',
    ground_truth_nutrients_provided=False,supplied_usda_per100g_values=True,min_pixels=200704,max_pixels=1003520,attention='sdpa',dtype='bfloat16',
    package_manifest=load(HERE/'manifest.json'),source_strategy_config=t['source_config'],
    source_strategy_config_note='Historical Gemma provenance ONLY. Effective Qwen settings are top-level fields.',
    started_utc=datetime.now(timezone.utc).isoformat(),job_id=os.environ.get('SLURM_JOB_ID'),**software))
  save(dest/'_details/retrieval.json',{c['case_id']:c['retrieval_context'] for c in t['cases']})
  for num,c in enumerate(t['cases'],1):
   file=dest/'antworten'/(c['case_id']+'.json')
   if file.exists():
    rec=load(file)
    if rec['input']!=c['input'] or rec['condition']!=t['condition']:raise ValueError('Resume mismatch')
    print('SKIP',t['condition'],c['case_id'],flush=True);continue
   image=None
   if not mock and t['task']=='image':
    with Image.open(Path.home()/'diabetes-food/data/Meal Images'/Path(c['input']['image']).name) as im:image=ImageOps.exif_transpose(im).convert('RGB')
   messages=[];stages=[];start=time.monotonic()
   for i,user in enumerate(c['user_turns']):
    messages.append(copy.deepcopy(user));last=i==len(c['user_turns'])-1;budget=4096 if last else 1024
    if mock:
     raw='Step 1: test.\nFINAL ANSWER: {"energy_kcal": 400, "carbohydrates_g": 40, "protein_g": 20, "fat_g": 10}' if last else '1. Identify foods.\n2. Calculate totals.'
     res=dict(raw_answer=raw,generated_tokens=50,token_limit_reached=False)
    else:
     prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
     inp=processor(text=[prompt],**({'images':[image]} if image is not None else {}),return_tensors='pt').to('cuda:0')
     with torch.inference_mode():out=model.generate(**inp,max_new_tokens=budget,do_sample=False,temperature=None,top_p=None,top_k=None)
     ts=out[0,inp['input_ids'].shape[1]:].tolist();ended=bool(ts and ts[-1] in stop)
     res=dict(raw_answer=processor.decode(ts,skip_special_tokens=True).strip(),generated_tokens=len(ts)-int(ended),token_limit_reached=not ended and len(ts)>=budget)
     del inp,out
    stages.append(dict(stage=i+1,max_new_tokens=budget,**res))
    if not last:messages.append({'role':'assistant','content':[{'type':'text','text':res['raw_answer']}]})
   answer,status,valid=parse(res['raw_answer'])
   rec=dict(case_id=c['case_id'],task=t['task'],condition=t['condition'],input=c['input'],messages=messages,**res,
     parsed_answer=answer,json_status=status,schema_valid=valid,strict_format_valid=valid and status=='final_answer_json',
     stages=stages,any_stage_token_limit_reached=any(s['token_limit_reached'] for s in stages),
     total_generated_tokens=sum(s['generated_tokens'] for s in stages),elapsed_seconds=time.monotonic()-start,
     job_id=os.environ.get('SLURM_JOB_ID'),mock=mock)
   save(file,rec)
   print(f"{t['folder']}/{t['condition']} [{num}/{len(t['cases'])}] {c['case_id']} | {status} | valid={valid} | limit={res['token_limit_reached']}",flush=True)
 print('ALL EIGHT TRIALS GENERATED',flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),'--mock' in sys.argv)
