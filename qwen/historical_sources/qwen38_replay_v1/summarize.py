import json, os, subprocess, sys
from pathlib import Path

project = Path.home() / 'diabetes-food'
scripts = Path(__file__).resolve().parent
job = os.environ['SLURM_JOB_ID']
runs = sorted((project/'results').glob(f'qwen38_*_{job}'))
summary=[]
for run in runs:
    config=json.loads((run/'run_config.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted(run.glob('MEAL*.json'))]
    row={'run':str(run),'task':config['task'],'condition':config['condition'],
         'count':len(records),'schema_valid':sum(bool(r.get('schema_valid')) for r in records),
         'strict_json':sum(bool(r.get('strict_format_valid')) for r in records),
         'truncated':sum(bool(r.get('token_limit_reached')) for r in records)}
    valid_ids={f'MEAL{i:02d}' for i in range(20)}
    complete=len(records)==20 and {r['meal_id'] for r in records}==valid_ids
    row['complete']=complete
    evaluator=None
    if config['task']=='closed_set_recognition': evaluator='evaluate_closed.py'
    if config['task']=='image_nutrition_with_correct_labels': evaluator='evaluate_nutrition_baseline.py'
    if evaluator and complete and row['schema_valid']==20 and row['truncated']==0:
        result=subprocess.run([sys.executable,str(scripts/evaluator),str(run)])
        row['evaluation_exit_code']=result.returncode
    elif evaluator:
        row['evaluation']='BLOCKED: incomplete, invalid or truncated outputs; no silent exclusion.'
    else:
        row['evaluation']='Manual semantic evaluation needed for new open-set answers.'
    summary.append(row)
path=project/'results'/f'qwen38_suite_{job}.json'
path.write_text(json.dumps(summary,indent=2))
print('\nSUITE SUMMARY:',path,flush=True)
for row in summary: print(json.dumps(row),flush=True)
if len(runs)!=6 or any(not r['complete'] for r in summary):
    raise SystemExit('Suite incomplete; see logs and preserved per-meal files.')
if any(r.get('evaluation_exit_code',0)!=0 or r['schema_valid']!=20 or r['truncated'] for r in summary):
    raise SystemExit('Suite has outputs requiring review.')
