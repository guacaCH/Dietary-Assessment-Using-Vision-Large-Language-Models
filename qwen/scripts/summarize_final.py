"""Recalculate tables from submitted comparison CSVs. Never modify source files.
Open-set uses final human counts. Closed-set uses the recorded exact-category
comparison, rather than claiming old [ungeprueft] rows were manually reviewed.
"""
import argparse,csv,json,statistics,math
from pathlib import Path
from shared import ROOT,FIELDS,save

def rows(p):
    text=p.read_text(encoding='utf-8-sig')
    return list(csv.DictReader(text.splitlines(keepends=True),delimiter=';'))
def number(s):return float(str(s).strip().replace(',','.'))
def truth(s):return str(s).strip().lower() in ('true','wahr','1')
def summarize(dest):
    if dest.exists():raise SystemExit('Output directory exists. Choose a fresh directory.')
    summaries=[];warnings=[]
    for d in sorted((ROOT/'results/final').glob('0[1-4]*/*')):
        if not d.is_dir():continue
        source=d/'vergleich.csv';method='submitted_comparison'
        if d.parent.name.startswith('02') and d.name!='baseline':
            source=d/'_details/evaluation_exact_v1/vergleich.csv';method='exact_category_matching'
        rs=rows(source)
        if rs and 'Nutrient' in rs[0]:
            pivot={}
            for row in rs:
                target=pivot.setdefault(row['Meal_ID'],{'ID':row['Meal_ID'],'Auswertbar':'True'})
                target[row['Nutrient']+'_Referenz']=row['Reference']
                target[row['Nutrient']+'_Schaetzung']=row['Prediction']
                if not row['Prediction'].strip():target['Auswertbar']='False'
            rs=list(pivot.values())
        s={'task':d.parent.name,'condition':d.name,'cases':len(rs),'source':str(source.relative_to(ROOT)),'method':method}
        if d.parent.name[:2] in ('01','02'):
            if d.parent.name.startswith('01'):
                tp=sum(number(x['Richtig']) for x in rs)
                fp=sum(number(x['Anzahl_Vorhersagen'])-number(x['Richtig']) for x in rs)
                fn=sum(number(x['Anzahl_Referenz'])-number(x['Richtig']) for x in rs)
                full=sum(number(x['Richtig'])==number(x['Anzahl_Vorhersagen'])==number(x['Anzahl_Referenz']) for x in rs)
                s['method']='final_user_supplied_semantic_counts'
            else:
                prefix='Exakte_' if 'Exakte_TP' in rs[0] else ''
                tp=sum(number(x[prefix+'TP']) for x in rs);fp=sum(number(x[prefix+'FP']) for x in rs);fn=sum(number(x[prefix+'FN']) for x in rs)
                full=sum(truth(x.get('Exakt_vollstaendig',x.get('Vollstaendig_richtig'))) for x in rs)
            s.update(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,fully_correct_meals=full,meal_accuracy=full/len(rs))
            old=json.loads((d/'kennzahlen.json').read_text())
            if 'micro_f1' in old and not math.isclose(old['micro_f1'],s['f1'],abs_tol=1e-9):warnings.append({'trial':str(d.relative_to(ROOT)),'issue':'stored F1 differs from CSV-derived F1','old':old['micro_f1'],'recomputed':s['f1']})
        else:
            valid=[r for r in rs if truth(r['Auswertbar'])];s['valid_cases']=len(valid);s['coverage']=len(valid)/len(rs);s['metrics']={}
            for f in FIELDS:
                pairs=[(number(r[f+'_Referenz']),number(r[f+'_Schaetzung'])) for r in valid]
                err=[b-a for a,b in pairs];ape=[abs(b-a)/abs(a)*100 for a,b in pairs if a!=0]
                s['metrics'][f]={'mae':statistics.mean(map(abs,err)) if err else None,'mape_percent':statistics.mean(ape) if ape else None,'mean_signed_error':statistics.mean(err) if err else None,'n_mae':len(err),'n_mape':len(ape)}
            old=json.loads((d/'kennzahlen.json').read_text())
            for f in FIELDS:
                if not math.isclose(old['metrics'][f]['mae'],s['metrics'][f]['mae'],abs_tol=1e-5):warnings.append({'trial':str(d.relative_to(ROOT)),'issue':'stored MAE differs from CSV-derived MAE','field':f})
        summaries.append(s)
    save(dest/'summary.json',summaries);save(dest/'consistency_warnings.json',warnings)
    fields=['task','condition','cases','valid_cases','coverage','precision','recall','f1','fully_correct_meals','nutrient','mae','mape_percent','n_mae','n_mape','method']
    with (dest/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader()
        for s in summaries:
            if 'metrics' in s:
                for k,v in s['metrics'].items():w.writerow({**s,'nutrient':k,**v})
            else:w.writerow(s)
    print(f'{len(summaries)} trials summarized; {len(warnings)} consistency warnings. Sources unchanged.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();summarize(a.output)
