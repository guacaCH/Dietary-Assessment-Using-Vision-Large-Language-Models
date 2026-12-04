import sys,json,hashlib,zipfile
from pathlib import Path
from runner import QwenGenerator,MockGenerator,run_trial
from group_common import HERE,IMAGE_DIR,ABLATION_TRIALS,load_cases,load_categories,load_cot_strategies,user_message,build_ablation_turns
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def check():
    cases=load_cases(IMAGE_DIR); cats=load_categories(); strategies=load_cot_strategies()
    actual={}
    for t in ABLATION_TRIALS:
        for c in cases[t.task]:
            turns=build_ablation_turns(t,c,cats,strategies)
            msgs=[user_message(s,i==0 and t.task!='text') for i,s in enumerate(turns)]
            actual[t.task+'/'+t.condition+'/'+c['case_id']]=digest([c,msgs])
    expected=json.loads((HERE/'expected.json').read_text())
    if actual!=expected:raise ValueError('Gemma input or prompt mismatch: '+str([k for k in actual.keys()|expected.keys() if actual.get(k)!=expected.get(k)][:10]))
    print('Verified all 440 cases, ordered user turns, image hashes and inputs against Gemma records.',flush=True)
    return cases,cats,strategies
if __name__=='__main__':
    cases,cats,strategies=check()
    if sys.argv[1]=='check':sys.exit(0)
    root=Path(sys.argv[2])
    gen=MockGenerator() if sys.argv[1]=='mock' else QwenGenerator(Path.home()/'diabetes-food/models/Qwen3.8-27B')
    for t in ABLATION_TRIALS:
        print('START',t.path,flush=True)
        run_trial(gen,t,cases[t.task],cats,None,{},root,False,strategies)
    assert sum(len(list((root/t.path/'antworten').glob('*.json'))) for t in ABLATION_TRIALS)==440
