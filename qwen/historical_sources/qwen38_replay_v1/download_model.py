import json
from pathlib import Path
from huggingface_hub import snapshot_download

REPO = 'Qwen/Qwen3.8-27B'
REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
folder = Path.home() / 'diabetes-food/models/Qwen3.8-27B'
folder.mkdir(parents=True, exist_ok=True)
receipt = folder / 'download_complete.json'
if receipt.exists():
    old = json.loads(receipt.read_text())
    if old.get('revision') != REVISION:
        raise RuntimeError('Existing model revision differs; do not mix revisions.')
print('Download:', REPO, REVISION, flush=True)
snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(folder),
                  allow_patterns=['*.json', '*.jinja', '*.txt', '*.model', '*.safetensors', 'README.md'],
                  max_workers=4)
index = json.loads((folder / 'model.safetensors.index.json').read_text())
for name in set(index['weight_map'].values()):
    if not (folder / name).is_file() or (folder / name).stat().st_size == 0:
        raise RuntimeError('Missing model shard: ' + name)
config = json.loads((folder / 'config.json').read_text())
if config.get('model_type') != 'qwen3_5':
    raise RuntimeError('Unexpected architecture.')
receipt.write_text(json.dumps({'repo':REPO,'revision':REVISION},indent=2))
print('DOWNLOAD COMPLETE:', folder, flush=True)
