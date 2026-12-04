"""Download the exact recorded revision, without bundling weights in Git."""
import argparse
from pathlib import Path
from shared import ROOT, load, save
p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,default=ROOT/'models/Qwen3.8-27B');a=p.parse_args()
identity=load(ROOT/'protocol/model_identity.json')
receipt=a.destination/'download_complete.json'
if receipt.exists() and load(receipt)!=identity:raise SystemExit('Existing receipt has a different model identity')
from huggingface_hub import snapshot_download
snapshot_download(repo_id=identity['repo'],revision=identity['revision'],local_dir=str(a.destination),allow_patterns=['*.json','*.jinja','*.txt','*.model','*.safetensors','README.md'])
index=load(a.destination/'model.safetensors.index.json')
for file in set(index['weight_map'].values()):
    path=a.destination/file
    if not path.is_file() or path.stat().st_size==0:raise SystemExit(f'Missing shard: {file}')
save(receipt,identity)
print(a.destination)
