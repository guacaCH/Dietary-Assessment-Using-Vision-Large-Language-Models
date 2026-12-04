import sys,shutil,subprocess,os
from pathlib import Path
from datetime import datetime,timezone
from common import *
project=Path.home()/'diabetes-food'
if len(sys.argv)>1:
 root=Path(sys.argv[1]).expanduser().resolve()
 if root.parent!=project/'results/Qwen3.8-27B' or not root.name.startswith('CoT_RAG_Alle_Strategien_'):raise ValueError('Not a RAG suite directory')
 code=root/'_details/package'
 if load(code/'manifest.json')!=load(HERE/'manifest.json'):raise ValueError('Resume package mismatch')
 if Path(str(root)+'.tar.gz').exists():raise ValueError('Already packaged; inspect status first, do not resubmit')
else:
 verify()
 root=project/'results/Qwen3.8-27B'/('CoT_RAG_Alle_Strategien_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
 code=root/'_details/package';code.parent.mkdir(parents=True,exist_ok=False)
 shutil.copytree(HERE,code,ignore=shutil.ignore_patterns('__pycache__'))
env=os.environ.copy();env['SUITE_ROOT']=str(root)
(project/'logs').mkdir(exist_ok=True)
res=subprocess.run(['sbatch',str(code/'run.sbatch')],env=env,text=True,capture_output=True)
print(res.stdout,end='');print(res.stderr,end='',file=sys.stderr)
print('ERGEBNISORDNER:',root)
if res.returncode:
 print('After fixing Slurm resource settings, retry using: bash qwen_cot_rag_all/start.sh "'+str(root)+'"')
sys.exit(res.returncode)
