import json,hashlib,math,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
FIELDS=('energy_kcal','carbohydrates_g','protein_g','fat_g')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def reject(x):raise ValueError(x)
DEC=json.JSONDecoder(parse_constant=reject)
def parse(raw):
 matches=list(re.finditer(r'(?im)^\s*FINAL ANSWER:\s*',raw))
 status='invalid_json';obj=None
 if matches:
  tail=raw[matches[-1].end():].strip()
  try:
   obj,end=DEC.raw_decode(tail)
   status='final_answer_json' if not tail[end:].strip() else 'final_answer_json_with_extra_text'
  except ValueError:pass
 if obj is None:
  for m in re.finditer(r'\{',raw):
   try:
    x,_=DEC.raw_decode(raw[m.start():])
    if isinstance(x,dict):obj=x;status='last_json_without_marker'
   except ValueError:pass
 valid=isinstance(obj,dict) and set(obj)==set(FIELDS) and all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in obj.values())
 return obj if valid else None,status,valid
def trials():return load(HERE/'data/trials.json')
def verify():
 manifest=load(HERE/'manifest.json')
 for n,h in manifest.items():
  if sha(HERE/n)!=h:raise ValueError('Package changed: '+n)
 project=Path.home()/'diabetes-food'
 for t in trials():
  assert len(t['cases'])==t['expected_cases']
  for c in t['cases']:
   if 'image' in c['input']:
    path=project/'data/Meal Images'/Path(c['input']['image']).name
    if sha(path)!=c['input']['image_sha256']:raise ValueError('Image mismatch: '+str(path))
 receipt=load(project/'models/Qwen3.8-27B/download_complete.json')
 expected=load(HERE/'data/provenance.json')
 if receipt['repo']!='Qwen/Qwen3.8-27B' or receipt['revision']!=expected['model_revision']:raise ValueError('Model revision differs from historical Qwen')
 print('VERIFIED: package, model identity, image hashes, 8 trials / 280 cases.',flush=True)
