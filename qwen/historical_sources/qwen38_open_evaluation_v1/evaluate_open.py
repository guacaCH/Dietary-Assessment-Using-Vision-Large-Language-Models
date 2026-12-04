"""Reproducible scoring of the reviewed Qwen3.8 open-set answers; no model call."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=';')
        writer.writeheader()
        writer.writerows(rows)

def metrics(tp, predicted, references):
    return {
        'true_positives': tp, 'false_positives': predicted-tp,
        'false_negatives': references-tp,
        'micro_precision': tp/predicted if predicted else 0,
        'micro_recall': tp/references if references else 0,
        'micro_f1': 2*tp/(predicted+references) if predicted+references else 0,
    }

def evaluate(root, output_root=None):
    refs = read(HERE/'reference_labels.json')
    review = read(HERE/'review_decisions.json')
    assert set(refs) == {f'MEAL{i:02d}' for i in range(20)}
    all_summaries = {}
    prepared = []
    for condition in ['baseline', 'cot']:
        run = root/condition
        config = read(run/'run_config.json')
        assert config['task'] == 'open_set_recognition'
        assert config['condition'] == condition
        assert config['model'] == 'Qwen/Qwen3.8-27B'
        paths = sorted(run.glob('MEAL*.json'))
        assert {p.stem for p in paths} == set(refs)
        item_rows, meal_rows, prediction_rows = [], [], []
        hashes = {}
        general_total = wrong_total = strict_total = 0
        total_predictions = tp = 0
        complete_ids = []
        formats = Counter()
        for path in paths:
            meal = path.stem
            entry = review['conditions'][condition][meal]
            assert digest(path) == entry['prediction_sha256'], f'{meal}: answer changed; re-review required'
            record = read(path)
            assert record['meal_id'] == meal
            assert record['schema_valid'] is True
            assert record['token_limit_reached'] is False
            answer = record['parsed_answer']
            assert set(answer) == {'foods'}
            predictions = answer['foods']
            assert isinstance(predictions, list)
            assert all(isinstance(p,str) and p.strip() for p in predictions)
            references = refs[meal]
            assert len(set(references)) == len(references)
            hashes[path.name] = digest(path)
            assigned = {}
            used = {}
            for match in entry['matches']:
                food, prediction = match['reference'], match['prediction']
                assert food in references and food not in assigned
                assert match['rating'] in ['richtig','zu_allgemein']
                available = [i for i,p in enumerate(predictions) if p==prediction and i not in used]
                assert available, f'{meal}: missing or already consumed prediction {prediction}'
                index = available[0]
                used[index] = match
                assigned[food] = match
            correct = general = 0
            for food in references:
                match = assigned.get(food)
                rating = match['rating'] if match else 'falsch_oder_nicht_erkannt'
                correct += rating=='richtig'
                general += rating=='zu_allgemein'
                item_rows.append({'Meal_ID':meal,'Referenz':food,
                    'Zugeordnete_Vorhersage': match['prediction'] if match else '',
                    'Bewertung':rating,
                    'Begruendung':match['reason'] if match else review['notes'].get(meal,'Keine passende Vorhersage.')})
            for i,prediction in enumerate(predictions):
                match=used.get(i)
                prediction_rows.append({'Meal_ID':meal,'Listenposition':i+1,'Vorhersage':prediction,
                    'Referenz':match['reference'] if match else '',
                    'Bewertung':match['rating'] if match else 'falsch_oder_zusaetzlich',
                    'Zaehlt_als_TP':bool(match and match['rating']=='richtig'),
                    'Zaehlt_als_FP':not bool(match and match['rating']=='richtig')})
            complete=correct==len(references) and correct==len(predictions)
            if complete: complete_ids.append(meal)
            tp+=correct; total_predictions+=len(predictions)
            general_total+=general; wrong_total+=len(references)-correct-general
            strict_total+=bool(record['strict_format_valid']);formats[record['json_status']]+=1
            meal_rows.append({'Meal_ID':meal,'Referenz_Lebensmittel':' | '.join(references),
                'Qwen_Lebensmittel':' | '.join(predictions),'Anzahl_Referenz':len(references),
                'Anzahl_Vorhersagen':len(predictions),'Richtig':correct,'Zu_allgemein':general,
                'Falsch_oder_nicht_erkannt':len(references)-correct-general,
                'TP':correct,'FP':len(predictions)-correct,'FN':len(references)-correct,
                'Vollstaendig_richtig':complete,'Direkt_formatkonform':record['strict_format_valid'],
                'JSON_Status':record['json_status'],'Bewertungsnotizen':review['notes'].get(meal,''),
                'Originalantwort':record['raw_answer']})
        n_ref=sum(map(len,refs.values()))
        assert n_ref==44 and tp+general_total+wrong_total==44
        result={'model':config['model'],'condition':condition,'policy':review['policy'],'status':review['status'],
            'images':20,'reference_items':n_ref,'predicted_items':total_predictions,'correct':tp,
            'too_general':general_total,'wrong_or_missing':wrong_total,
            **metrics(tp,total_predictions,n_ref),
            'fully_correct_meals':len(complete_ids),'fully_correct_meal_ids':complete_ids,
            'fully_correct_meals_fraction':len(complete_ids)/20,
            'direct_format_valid':strict_total,'json_status_counts':dict(formats),
            'reference_source':review['reference_source'],
            'reference_labels_sha256':digest(HERE/'reference_labels.json'),
            'review_decisions_sha256':digest(HERE/'review_decisions.json'),
            'evaluator_sha256':digest(Path(__file__)),
            'prediction_sha256':hashes,
            'lasagna_sensitivity':{
                'description':'If unspecified meat filling makes lasagna too general: one fewer TP and complete meal.',
                **metrics(tp-1,total_predictions,n_ref),
                'fully_correct_meals':len(complete_ids)-1,
            }}
        assert sum(x['Zaehlt_als_TP'] for x in prediction_rows)==tp
        assert sum(x['Zaehlt_als_FP'] for x in prediction_rows)==result['false_positives']
        target=(output_root/condition if output_root else run)/'evaluation_open_review_v1'
        prepared.append((target,item_rows,meal_rows,prediction_rows,result))
        all_summaries[condition]=result
    # All 40 records must pass validation before writing any evaluation.
    for target,items,meals,preds,result in prepared:
        target.mkdir(parents=True,exist_ok=True)
        for filename,rows in [('bewertung_lebensmittel.csv',items),('bewertung_mahlzeiten.csv',meals),('bewertung_vorhersagen.csv',preds)]:
            write_csv(target/filename,rows,list(rows[0]))
        for filename,data in [('kennzahlen.json',result),('bewertungsregeln_und_zuordnungen.json',review)]:
            (target/filename).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
        print(f"{result['condition']}: TP={result['correct']}, predictions={result['predicted_items']}, "
              f"general={result['too_general']}, wrong/missing={result['wrong_or_missing']}, "
              f"P={result['micro_precision']:.1%}, R={result['micro_recall']:.1%}, "
              f"F1={result['micro_f1']:.1%}, complete={result['fully_correct_meals']}/20")
        print('Saved:',target)
    return all_summaries

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.home()/'diabetes-food/results/Qwen3.8-27B/19704328/01_Recognition_Open')
    parser.add_argument('--output-root',type=Path)
    args=parser.parse_args()
    evaluate(args.root,args.output_root)
