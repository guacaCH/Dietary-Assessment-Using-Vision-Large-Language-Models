"""Check file hashes, complete trial coverage and raw-answer provenance."""
from shared import ROOT,load,sha,trials
manifest=load(ROOT/'provenance/files.sha256.json')
for name,digest in manifest.items():
    if sha(ROOT/name)!=digest:raise SystemExit(f'Changed or corrupt file: {name}')
count=0
for t in trials():
    dest=ROOT/'results/final'/t['folder']/t['condition']/'antworten'
    files=sorted(dest.glob('*.json'));assert len(files)==t['expected_cases'],str(dest)
    assert {p.stem for p in files}=={c['case_id'] for c in t['cases']}
    for p,c in zip(files,t['cases']):
        a=load(p)
        if 'messages' in a:assert c['user_turns']==[m for m in a['messages'] if m['role']=='user']
        assert all(m['role']=='user' for m in c['user_turns'])
    count+=len(files)
print(f'PASS: {len(manifest)} file hashes; {len(trials())} trials; {count} saved answers. Saved does not mean valid.')
