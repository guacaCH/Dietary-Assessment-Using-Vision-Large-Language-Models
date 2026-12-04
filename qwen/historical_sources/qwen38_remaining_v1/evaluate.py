import argparse
import csv
from pathlib import Path
from common import FIELDS,load,save,sha,parse

TRIALS=[('image','cot_rag','03_Nutrition_Image',20),('text','baseline','04_Nutrition_Text',50),('text','cot','04_Nutrition_Text',50),('text','cot_rag','04_Nutrition_Text',50)]

def mean(values):return sum(values)/len(values) if values else None

def evaluate(root):
    refs=load(root/'_details/prepared/evaluation_references.json')
    prep=load(root/'_details/prepared/preparation_report.json')
    suites=[]
    for task,condition,folder,expected in TRIALS:
        directory=root/folder/condition
        references=refs[task]
        if len(references)!=expected:raise ValueError('Incorrect reference count')
        existing=list((directory/'antworten').glob('*.json'))
        if any(p.stem not in references for p in existing):raise ValueError('Unexpected answer ID')
        rows=[]; errors={key:[] for key in FIELDS}; apes={key:[] for key in FIELDS}; signed={key:[] for key in FIELDS}
        excluded=[];zeros={key:[] for key in FIELDS};valid_count=strict_count=0;hashes={}
        for cid,target in references.items():
            path=directory/'antworten'/f'{cid}.json'
            record=load(path) if path.exists() else None
            valid=False;reason='missing_answer';answer=None
            if record:
                if record['case_id']!=cid or record['task']!=task or record['condition']!=condition:raise ValueError('Answer identity mismatch')
                hashes[path.name]=sha(path)
                answer,status,good=parse(record['raw_answer'])
                if answer!=record['parsed_answer'] or good!=record['schema_valid'] or status!=record['json_status']:raise ValueError('Saved parser result inconsistent')
                valid=good and not record['token_limit_reached']
                reason='' if valid else ('token_limit_reached' if record['token_limit_reached'] else 'invalid_schema_or_json')
                strict_count+=bool(record['strict_format_valid'])
            row={'ID':cid,'Auswertbar':valid,'Problem':reason,'Direkt_JSON':record['strict_format_valid'] if record else False,'Originalantwort':record['raw_answer'] if record else ''}
            if valid:valid_count+=1
            else:excluded.append({'id':cid,'reason':reason})
            for key in FIELDS:
                ref=target[key];prediction=answer[key] if valid else None
                error=prediction-ref if valid else None
                absolute=abs(error) if valid else None
                ape=100*absolute/ref if valid and ref!=0 else None
                row.update({key+'_Referenz':ref,key+'_Schaetzung':prediction,key+'_Fehler_mit_Vorzeichen':error,key+'_Absoluter_Fehler':absolute,key+'_Prozentfehler':ape})
                if valid:
                    errors[key].append(absolute);signed[key].append(error)
                    if ref!=0:apes[key].append(ape)
                    else:zeros[key].append(cid)
            rows.append(row)
        metrics={key:{'unit':'kcal' if key=='energy_kcal' else 'g','mae':mean(errors[key]),'mape_percent':mean(apes[key]),'mean_signed_error':mean(signed[key]),'n_mae':len(errors[key]),'n_mape':len(apes[key]),'zero_reference_ids_excluded_from_mape':zeros[key]} for key in FIELDS}
        summary={'task':task,'condition':condition,'expected_cases':expected,'saved_answers':len(existing),'valid_cases':valid_count,'complete':valid_count==expected,'strict_json_answers':strict_count,'format_requirement_met':strict_count==expected,'coverage':valid_count/expected,'excluded_cases':excluded,'metrics':metrics,'reference_policy':'Supplied references, with documented MEAL13 correction for images. Text references unchanged.','zero_policy':'Zero references excluded only from MAPE, included in MAE.','metric_policy':'Invalid/truncated/missing answers excluded explicitly. If any are excluded, metrics are partial and not a full-set comparison.','prediction_sha256':hashes,'reference_sha256':sha(root/'_details/prepared/evaluation_references.json')}
        if task=='image':summary['correction']=prep['reference_correction']
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/'vergleich.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=';');writer.writeheader();writer.writerows({k:(format(v,'.8f').rstrip('0').rstrip('.').replace('.',',') if type(v) is float else v) for k,v in row.items()} for row in rows)
        save(directory/'kennzahlen.json',summary)
        save(directory/'_details/error_analysis.json',{'positive_signed_error_means':'overestimation','largest_absolute_errors':{key:[{'id':r['ID'],'reference':r[key+'_Referenz'],'prediction':r[key+'_Schaetzung'],'absolute_error':r[key+'_Absoluter_Fehler']} for r in sorted([r for r in rows if r['Auswertbar']],key=lambda r:r[key+'_Absoluter_Fehler'],reverse=True)[:5]] for key in FIELDS}})
        suites.append(summary)
        print(f'{folder}/{condition}: {valid_count}/{expected} auswertbar, {strict_count}/{expected} direkt JSON',flush=True)
        for key,m in metrics.items(): print(f'  {key}: MAE={m["mae"]}, MAPE={m["mape_percent"]}, n={m["n_mae"]}/{m["n_mape"]}',flush=True)
    save(root/'00_status.json',{'all_complete':all(s['complete'] for s in suites),'all_raw_answers_strict_json':all(s['format_requirement_met'] for s in suites),'previous_image_trials':'results/Qwen3.8-27B/19704328','trials':suites,'remaining_project_work':['Align protocol and semantic recognition rules with Gemma team.','Model comparison, interpretation/error analysis and report.','Resolve assignment wording discrepancies (50 supplied text questions vs 100 in introduction) with instructor if needed.'],'data_limitations':prep['limitations']})
    return all(s['complete'] for s in suites)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    raise SystemExit(0 if evaluate(a.root) else 2)
