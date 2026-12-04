"""Evaluate NEW runs separately; open-set requires human semantic scoring.
No guesses about synonyms and no overwriting of final hand-reviewed files.
"""
import argparse,csv,statistics
from collections import Counter
from pathlib import Path
from shared import ROOT,FIELDS,load,save,parse,references,trials

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise SystemExit('Output exists; choose a fresh directory.')
    refs=references();ragrefs=load(ROOT/'data/rag_references.json');cats=load(ROOT/'data/closed_set_categories.json')['categories']
    for t in trials():
        src=a.run/t['folder']/t['condition']
        if not src.is_dir():continue
        out=a.output/t['folder']/t['condition'];records=[];validn=0;errs={f:[] for f in FIELDS};apes={f:[] for f in FIELDS};tp=fp=fn=full=0
        for c in t['cases']:
            cid=c['case_id'];f=src/'antworten'/f'{cid}.json';rec=load(f) if f.exists() else None
            pred,status,valid=parse(t['task'],t['condition'],rec['raw_answer']) if rec else (None,'missing',False)
            usable=valid and not rec.get('token_limit_reached',False) if rec else False
            if t['task']=='closed' and usable:
                foods=pred['foods'];usable=all(x in cats for x in foods) and len(foods)==len(set(foods))
            validn+=bool(usable)
            row={'ID':cid,'Auswertbar':usable,'JSON_Status':status,'Tokenlimit_erreicht':bool(rec and rec.get('token_limit_reached')),'Originalantwort':rec['raw_answer'] if rec else ''}
            if t['task'] in ('image','text'):
                targets=ragrefs[t['task']][cid] if t['condition'].endswith('_rag') else refs[t['task']][cid]
                for field in FIELDS:
                    target=targets[field];value=pred[field] if usable else None
                    row.update({field+'_Referenz':target,field+'_Schaetzung':value})
                    if usable:
                        errs[field].append(abs(value-target))
                        if target!=0:apes[field].append(100*abs(value-target)/abs(target))
            else:
                actual=pred['foods'] if usable else [];target=refs['recognition'][cid]
                row.update(Referenz_Lebensmittel=' | '.join(target),Qwen_Lebensmittel=' | '.join(actual),Anzahl_Referenz=len(target),Anzahl_Vorhersagen=len(actual))
                if t['task']=='open':row.update(Richtig='',Zu_allgemein='',Bewertungsnotizen='[ungeprueft] Manual semantic review required')
                else:
                    hits=sum((Counter(actual)&Counter(target)).values());false=len(actual)-hits;miss=len(target)-hits
                    tp+=hits;fp+=false;fn+=miss;full+=int(usable and Counter(actual)==Counter(target));row.update(TP=hits,FP=false,FN=miss)
            records.append(row)
        summary={'task':t['task'],'condition':t['condition'],'expected_cases':len(records),'valid_cases':validn,'coverage':validn/len(records)}
        if t['task']=='open':summary['status']='MANUAL_REVIEW_REQUIRED; do not report semantic F1 yet'
        elif t['task']=='closed':summary.update(tp=tp,fp=fp,fn=fn,micro_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,fully_correct_meals=full,evaluation='exact category matching')
        else:summary['metrics']={f:{'mae':statistics.mean(errs[f]) if errs[f] else None,'mape_percent':statistics.mean(apes[f]) if apes[f] else None,'n_mae':len(errs[f]),'n_mape':len(apes[f])} for f in FIELDS}
        save(out/'kennzahlen.json',summary)
        with (out/'vergleich.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,list(records[0]),delimiter=';');w.writeheader();w.writerows(records)
        print(t['folder'],t['condition'],validn,'/',len(records))
if __name__=='__main__':main()
