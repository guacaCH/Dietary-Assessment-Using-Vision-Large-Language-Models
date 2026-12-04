"""Replay the frozen user turns, regenerating all intermediate assistant turns.
This portable entry point was added for repository delivery; it did not produce
historical results. Original production code remains in historical_sources/.
"""
import argparse, copy, time, sys, subprocess
from pathlib import Path
from shared import ROOT, load, save, sha, parse, trials

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--suite',choices=['baseline','cot','rag','all'],required=True)
    p.add_argument('--task',choices=['open','closed','image','text'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,default=ROOT/'models/Qwen3.8-27B')
    p.add_argument('--image-dir',type=Path,default=ROOT/'data/Meal_Images')
    p.add_argument('--dry-run',action='store_true',help='Validate frozen inputs and hashes, without loading a model')
    a=p.parse_args()
    selected=[t for t in trials() if (not a.task or t['task']==a.task) and (a.suite=='all' or (a.suite=='baseline' and t['condition']=='baseline') or (a.suite=='rag' and t['condition'].endswith('_rag')) or (a.suite=='cot' and t['condition']!='baseline' and not t['condition'].endswith('_rag')))]
    assert selected
    for t in selected:
        for c in t['cases']:
            assert all(m['role']=='user' for m in c['user_turns'])
            if 'image' in c['input']:
                image=a.image_dir/Path(c['input']['image']).name
                if not image.is_file(): raise SystemExit(f'Missing image: {image}. See data/README.md.')
                if sha(image)!=c['input']['image_sha256']:raise SystemExit(f'Image hash mismatch: {image}')
    if a.dry_run:
        print(f'Validated {len(selected)} trials and {sum(t["expected_cases"] for t in selected)} cases. No inference.');return
    if a.output.exists():raise SystemExit('Output already exists. Choose a NEW directory; final reviews must never be overwritten.')
    identity=load(ROOT/'protocol/model_identity.json')
    if load(a.model_dir/'download_complete.json')!=identity:raise SystemExit('Wrong model receipt/revision')
    import torch,transformers
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    from PIL import Image,ImageOps
    if not torch.cuda.is_available():raise SystemExit('Run inference in a GPU allocation, not on a login node.')
    a.output.mkdir(parents=True)
    (a.output/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    model=Qwen3_5ForConditionalGeneration.from_pretrained(str(a.model_dir),local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    processor=AutoProcessor.from_pretrained(str(a.model_dir),local_files_only=True,use_fast=True,size={'shortest_edge':200704,'longest_edge':1003520})
    stop=model.generation_config.eos_token_id;stop=set(stop if isinstance(stop,list) else [stop])
    for t in selected:
        dest=a.output/t['folder']/t['condition']
        save(dest/'_details/run_config.json',{k:v for k,v in t.items() if k!='cases'} | {'model':identity['repo'],'model_revision':identity['revision'],'entrypoint':'repository_portable_replay_v1','do_sample':False,'enable_thinking':False,'dtype':'bfloat16','attention':'sdpa','torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0),'frozen_trials_sha256':sha(ROOT/'protocol/trials.json')})
        for c in t['cases']:
            image=None
            if 'image' in c['input']:
                with Image.open(a.image_dir/Path(c['input']['image']).name) as im:image=ImageOps.exif_transpose(im).convert('RGB')
            messages=[];stages=[];start=time.monotonic()
            for i,user in enumerate(c['user_turns']):
                messages.append(copy.deepcopy(user));last=i==len(c['user_turns'])-1
                budget=t['max_new_tokens'] if last else t['stage1_max_new_tokens']
                prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                inp=processor(text=[prompt],**({'images':[image]} if image is not None else {}),return_tensors='pt').to('cuda:0')
                with torch.inference_mode():out=model.generate(**inp,max_new_tokens=budget,do_sample=False,temperature=None,top_k=None,top_p=None)
                ts=out[0,inp['input_ids'].shape[1]:].tolist();ended=bool(ts and ts[-1] in stop)
                res={'raw_answer':processor.decode(ts,skip_special_tokens=True).strip(),'generated_tokens':len(ts)-int(ended),'token_limit_reached':not ended and len(ts)>=budget}
                stages.append({'stage':i+1,'max_new_tokens':budget,**res})
                if not last:messages.append({'role':'assistant','content':[{'type':'text','text':res['raw_answer']}]})
                del inp,out
            parsed,status,valid=parse(t['task'],t['condition'],res['raw_answer'])
            save(dest/'antworten'/f'{c["case_id"]}.json',{'case_id':c['case_id'],'task':t['task'],'condition':t['condition'],'input':c['input'],'messages':messages,**res,'parsed_answer':parsed,'json_status':status,'schema_valid':valid,'strict_format_valid':valid and status in ('direct_json','final_answer_json'),'stages':stages,'elapsed_seconds':time.monotonic()-start})
            print(t['folder'],t['condition'],c['case_id'],status,flush=True)
    print('Finished. Evaluate into a separate directory using scripts/evaluate_new.py.')
if __name__=='__main__':main()
