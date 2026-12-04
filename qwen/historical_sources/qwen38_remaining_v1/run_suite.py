import argparse
import os
import time
from datetime import datetime,timezone
from pathlib import Path
import torch
import transformers
from PIL import Image, ImageOps
from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
from common import FIELDS,load,save,sha,parse,context

HERE=Path(__file__).resolve().parent

def main(project,root):
    prepared=root/'_details/prepared'
    protocol=load(root/'_details/protocol.json')
    inputs=load(prepared/'inference_inputs.json')
    retrieved=load(prepared/'retrieval.json')
    model_path=project/'models/Qwen3.8-27B'
    receipt=load(model_path/'download_complete.json')
    if receipt['repo']!=protocol['model'] or receipt['revision']!=protocol['model_revision']:
        raise RuntimeError('Model download differs from protocol.')
    if not torch.cuda.is_available():raise RuntimeError('Start with Slurm GPU allocation.')
    for case in inputs['image']:
        if sha(project/case['image'])!=case['image_sha256']:raise RuntimeError('Image changed since preparation.')
    save(root/'_details/software.json',{'torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0),'protocol_sha256':sha(root/'_details/protocol.json'),'input_sha256':sha(prepared/'inference_inputs.json'),'retrieval_sha256':sha(prepared/'retrieval.json'),'model_revision':receipt['revision'],'started_utc':datetime.now(timezone.utc).isoformat()})
    print('Lade Modell EINMAL für die vier neuen Versuche ...',flush=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(str(model_path),dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
    processor=AutoProcessor.from_pretrained(str(model_path),use_fast=True,size={'shortest_edge':protocol['min_pixels'],'longest_edge':protocol['max_pixels']},local_files_only=True)
    tasks=[('image','cot_rag','03_Nutrition_Image'),('text','baseline','04_Nutrition_Text'),('text','cot','04_Nutrition_Text'),('text','cot_rag','04_Nutrition_Text')]
    for task,condition,directory in tasks:
        dest=root/directory/condition
        if dest.exists():raise RuntimeError('Refusing to overwrite existing trial: '+str(dest))
        (dest/'antworten').mkdir(parents=True)
        (dest/'_details').mkdir()
        groups=retrieved[task] if condition=='cot_rag' else None
        config={**protocol,'task':task,'condition':condition,'expected_cases':len(inputs[task]),'retrieval_used':groups is not None,'reference_answers_provided':False,'reference_weights_provided':False if task=='image' else 'Only amounts already present in original question','inputs':inputs[task]}
        save(dest/'_details/run_config.json',config)
        if groups is not None:save(dest/'_details/retrieval.json',groups)
        print(f'\nSTART {directory}/{condition}',flush=True)
        for number,case in enumerate(inputs[task],1):
            cid=case['case_id']
            prompt=(protocol['image_prompt_template'].format(foods=__import__('json').dumps(case['foods'],ensure_ascii=False)) if task=='image' else protocol['text_prompt_template'].format(question=case['question']))
            if condition!='baseline':prompt=protocol['cot_instruction']+'\n\n'+prompt
            if groups is not None:prompt+='\n\n'+context(groups[cid])
            content=([{'type':'image'}] if task=='image' else [])+[{'type':'text','text':prompt}]
            text=processor.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            start=time.monotonic()
            if task=='image':
                with Image.open(project/case['image']) as original:image=ImageOps.exif_transpose(original).convert('RGB')
                encoded=processor(text=[text],images=[image],return_tensors='pt').to('cuda:0')
            else:encoded=processor(text=[text],return_tensors='pt').to('cuda:0')
            with torch.inference_mode():
                generated=model.generate(**encoded,max_new_tokens=protocol['max_new_tokens'],do_sample=False,temperature=None,top_p=None,top_k=None)
            tokens=generated[:,encoded['input_ids'].shape[1]:]
            raw=processor.batch_decode(tokens,skip_special_tokens=True)[0].strip()
            parsed,status,valid=parse(raw)
            record={'case_id':cid,'task':task,'condition':condition,'input':case,'prompt':prompt,'raw_answer':raw,'parsed_answer':parsed,'schema_valid':valid,'json_status':status,'strict_format_valid':status=='direct_json' and valid,'generated_tokens':int(tokens.shape[1]),'token_limit_reached':int(tokens.shape[1])>=protocol['max_new_tokens'],'elapsed_seconds':round(time.monotonic()-start,3)}
            save(dest/'antworten'/f'{cid}.json',record)
            print(f'[{number}/{len(inputs[task])}] {cid} | {status} | valid={valid} | limit={record["token_limit_reached"]}\n{raw}',flush=True)
            del encoded,generated,tokens
        print('VERSUCH ABGESCHLOSSEN:',dest,flush=True)
    print('ALLE VIER NEUEN VERSUCHE ABGESCHLOSSEN.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path.home()/'diabetes-food');p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();main(a.project,a.root)
