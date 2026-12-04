"""CPU preparation and single Slurm submission. Run with .venv-qwen38/bin/python."""
import os
import shutil
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path
from common import load,save,sha
from prepare import prepare

HERE=Path(__file__).resolve().parent
project=Path.home()/'diabetes-food'
expected_python=(project/'.venv-qwen38/bin/python').absolute()
if Path(sys.prefix).resolve()!=(project/'.venv-qwen38').resolve():
    raise SystemExit('Use: ~/diabetes-food/.venv-qwen38/bin/python qwen38_remaining_v1/submit.py')
protocol=load(HERE/'protocol.json')
receipt=load(project/'models/Qwen3.8-27B/download_complete.json')
if receipt['revision']!=protocol['model_revision'] or receipt['repo']!=protocol['model']:raise SystemExit('Wrong model revision.')
# Import check only, no model loading on login node.
from transformers import Qwen3_5ForConditionalGeneration,AutoProcessor
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
root=project/'results/Qwen3.8-27B'/f'Ergaenzung_{stamp}'
(root/'_details').mkdir(parents=True,exist_ok=False)
code=root/'_details/code';code.mkdir()
for path in HERE.iterdir():
    if path.is_file() and path.suffix in ['.py','.json','.sbatch','.txt']:
        shutil.copy2(path,code/path.name)
shutil.copy2(HERE/'protocol.json',root/'_details/protocol.json')
prepare(project,root/'_details/prepared')
(project/'logs').mkdir(exist_ok=True)
env=os.environ.copy();env['SUITE_ROOT']=str(root)
result=subprocess.run(['sbatch','--parsable',str(code/'remaining.sbatch')],cwd=project,env=env,capture_output=True,text=True)
if result.returncode:
    print(result.stdout);print(result.stderr)
    raise SystemExit('Submission failed. Prepared inputs retained at '+str(root))
job=result.stdout.strip().split(';')[0]
if not job.isdigit():raise SystemExit('Unexpected sbatch response: '+result.stdout)
record={'job_id':job,'root':str(root),'protocol_sha256':sha(root/'_details/protocol.json'),'code_sha256':{p.name:sha(p) for p in code.iterdir() if p.is_file()}}
save(root/'_details/submission.json',record)
save(HERE/'last_submission.json',record)
print('Submitted batch job',job)
print('Ergebnisordner:',root)
print('Status: squeue -j '+job)
print('Log: tail -n 40 ~/diabetes-food/logs/qwen38-rest-'+job+'.out')
