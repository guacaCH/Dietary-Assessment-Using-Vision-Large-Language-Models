"""Portable paths and the original, unmodified parsing implementations."""
import sys, json, hashlib, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'historical_sources/qwen_cot_4096'))
import group_common as original
spec = importlib.util.spec_from_file_location('original_rag_common', ROOT/'historical_sources/qwen_cot_rag_all/common.py')
rag = importlib.util.module_from_spec(spec); spec.loader.exec_module(rag)
FIELDS = original.FIELDS

def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, value):
    p=Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8'); temp.replace(p)
def parse(task, condition, raw):
    return rag.parse(raw) if condition.endswith('_rag') else original.parse_answer(task,condition,raw)
def trials(): return load(ROOT/'protocol/trials.json')
def references(): return original.load_references()
