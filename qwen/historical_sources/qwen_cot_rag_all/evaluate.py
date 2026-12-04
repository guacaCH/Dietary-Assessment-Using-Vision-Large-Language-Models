import csv,sys,statistics as st
from pathlib import Path
from common import *
def evaluate(root):
 refs=load(HERE/'data/references.json');allmetrics=[]
 for t in trials():
  dest=root/t['folder']/t['condition'];rows=[];errors={f:[] for f in FIELDS};apes={f:[] for f in FIELDS};signed={f:[] for f in FIELDS};excluded=[]
  strict=validn=saved=stage1limits=0
  for c in t['cases']:
   cid=c['case_id'];p=dest/'antworten'/(cid+'.json');a=load(p) if p.exists() else None
   reason='missing' if a is None else ''
   if a:
    saved+=1
    parsed,status,valid=parse(a['raw_answer'])
    assert (parsed,status,valid)==(a['parsed_answer'],a['json_status'],a['schema_valid'])
    if a.get('stages') and len(a['stages'])>1 and a['stages'][0]['token_limit_reached']:stage1limits+=1
    if a['token_limit_reached']:reason='token_limit_reached'
    elif not valid:reason='invalid_schema_or_json'
    strict+=bool(a['strict_format_valid'] and not a['token_limit_reached'])
   usable=not reason
   validn+=usable
   if reason:excluded.append(dict(id=cid,reason=reason))
   row={'ID':cid,'Auswertbar':usable,'Problem':reason,'Final_JSON_formatkonform':bool(a and a['strict_format_valid'] and not a['token_limit_reached']),'Originalantwort':a['raw_answer'] if a else ''}
   for f in FIELDS:
    truth=refs[t['task']][cid][f];pred=a['parsed_answer'][f] if usable else None
    row[f+'_Referenz']=truth;row[f+'_Schaetzung']=pred
    if usable:
     e=pred-truth;errors[f].append(abs(e));signed[f].append(e)
     if truth!=0:apes[f].append(100*abs(e)/abs(truth))
    row[f+'_Absoluter_Fehler']=abs(pred-truth) if usable else None
   rows.append(row)
  mean=lambda x:st.mean(x) if x else None
  summary=dict(task=t['task'],condition=t['condition'],expected_cases=t['expected_cases'],saved_answers=saved,valid_cases=validn,
    complete=validn==t['expected_cases'],strict_final_json_answers=strict,excluded_cases=excluded,
    first_stage_limit_cases=stage1limits,
    policy='Same final-output validity rule as earlier ablation. Earlier-stage limits reported separately. Missing/invalid/truncated outputs excluded from error means, not from coverage. MAPE excludes zero references.',
    metrics={f:dict(mae=mean(errors[f]),mape_percent=mean(apes[f]),mean_signed_error=mean(signed[f]),n_mae=len(errors[f]),n_mape=len(apes[f])) for f in FIELDS})
  save(dest/'kennzahlen.json',summary);save(dest/'_details/error_analysis.json',excluded)
  with (dest/'vergleich.csv').open('w',encoding='utf-8-sig',newline='') as fp:
   w=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter=';');w.writeheader();w.writerows(rows)
  (dest/'QUELLE.txt').write_text('CoT_RAG_Alle_Strategien: new inference. Four original strategy prompts plus frozen USDA context. See _details/run_config.json and root _details/package/data/provenance.json.\n',encoding='utf-8')
  allmetrics.append(summary);print(t['folder'],t['condition'],f'{validn}/{t["expected_cases"]} auswertbar',summary['metrics'],flush=True)
 save(root/'00_status.json',dict(expected_answers=280,saved_answers=sum(s['saved_answers'] for s in allmetrics),valid_answers=sum(s['valid_cases'] for s in allmetrics),trials=allmetrics))
if __name__=='__main__':evaluate(Path(sys.argv[1]))
