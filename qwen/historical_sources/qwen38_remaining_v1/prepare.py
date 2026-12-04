"""Prepare public inference inputs and separate evaluation references. CPU only."""
import argparse
import math
from pathlib import Path
import pandas as pd
from common import FIELDS, Retriever, load, save, sha, retrieval_for

HERE=Path(__file__).resolve().parent

def prepare(project,out):
    data=project/'data'
    sources={name:sha(data/name) for name in ['Images GT.xlsx','Questions 50.xlsx','FDC_USDA_subset.csv','nutrition_image_inputs_v1.json']}
    corpus_frame=pd.read_csv(data/'FDC_USDA_subset.csv')
    mapping={'energy_kcal':'Energy','carbohydrates_g':'Carbohydrate, by difference','protein_g':'Protein','fat_g':'Total lipid (fat)'}
    entries={}
    for _,r in corpus_frame.iterrows():
        fid=int(r['fdcid']);values={key:float(r[column]) for key,column in mapping.items()}
        if not all(math.isfinite(v) and v>=0 for v in values.values()):raise ValueError('Invalid USDA nutrients')
        if fid in entries:
            if entries[fid]['per_100g']!=values:raise ValueError(f'Conflicting duplicate FDC ID: {fid}')
            continue
        entries[fid]={'fdc_id':fid,'description':str(r['food']).strip(),'url':str(r['link']).strip(),'per_100g':values}
    supplement=load(HERE/'usda_supplement.json')
    for entry in supplement['entries']:
        fid=entry['fdc_id']
        if fid in entries:raise ValueError('Supplement duplicates original corpus')
        if not all(math.isfinite(v) and v>=0 for v in entry['per_100g'].values()):raise ValueError('Invalid supplement')
        entries[fid]=entry
    corpus=sorted(entries.values(),key=lambda x:x['fdc_id'])
    inputs=load(data/'nutrition_image_inputs_v1.json')
    expected={f'MEAL{i:02d}' for i in range(20)}
    if len(inputs)!=20 or {m['meal_id'] for m in inputs}!=expected:raise ValueError('Expected exactly 20 images')
    image_cases=[]
    for m in inputs:
        if set(m)!={'meal_id','image','foods'}:raise ValueError('Unexpected image input fields')
        image_path=(project/m['image']).resolve()
        if not image_path.is_relative_to((project/'data').resolve()):raise ValueError('Image outside data directory')
        if not image_path.is_file():raise FileNotFoundError(image_path)
        if not isinstance(m['foods'],list) or not m['foods'] or not all(isinstance(f,str) and f.strip() for f in m['foods']):raise ValueError('Invalid labels')
        image_cases.append({'case_id':m['meal_id'],'image':m['image'],'image_sha256':sha(image_path),'foods':m['foods']})
    questions=pd.read_excel(data/'Questions 50.xlsx',sheet_name='Sheet1')
    if len(questions)!=50:raise ValueError('Expected supplied set of 50 questions')
    qmap={'energy_kcal':'Energy (kcal)','carbohydrates_g':'Carbs (g)','protein_g':'Protein (g)','fat_g':'Fat (g)'}
    text_cases=[];text_refs={}
    for i,r in questions.iterrows():
        q=r['Questions'];cid=f'Q{i+1:03d}'
        if not isinstance(q,str) or not q.strip():raise ValueError('Empty question')
        text_cases.append({'case_id':cid,'question':q,'excel_row':i+2})
        text_refs[cid]={k:float(r[c]) for k,c in qmap.items()}
    gt=pd.read_excel(data/'Images GT.xlsx',sheet_name='Ground truths')
    gt['Meal_ID']=gt['Meal_ID'].astype(str).str.strip().str.upper()
    gt['Food']=gt['Food'].astype(str).str.strip()
    if set(gt['Meal_ID'])!=expected:raise ValueError('GT meal IDs mismatch')
    for m in inputs:
        if gt.loc[gt.Meal_ID.eq(m['meal_id']),'Food'].tolist()!=m['foods']:raise ValueError('GT labels mismatch')
    nutrient_columns=['Energy (kcal)','Carbohydrates (g)','Protein (g)','Fat (g)']
    for c in nutrient_columns:
        gt[c]=pd.to_numeric(gt[c],errors='raise')
        if not gt[c].map(lambda x:math.isfinite(x) and x>=0).all():raise ValueError('Invalid reference')
    correction_mask=gt.Meal_ID.eq('MEAL13') & gt.Food.eq('Chicken Curry') & gt['FDC ID'].eq(2706437)
    if correction_mask.sum()!=1:raise ValueError('MEAL13 correction target not unique')
    idx=gt.index[correction_mask][0];old=float(gt.at[idx,'Carbohydrates (g)'])
    per100=entries[2706437]['per_100g']['carbohydrates_g']
    if not math.isclose(per100,6.54):raise ValueError('Correction source changed')
    corrected=float(gt.at[idx,'Weight (g)'])*per100/100
    gt.at[idx,'Carbohydrates (g)']=corrected
    image_refs={meal:{key:float(group[col].sum()) for key,col in zip(FIELDS,nutrient_columns)} for meal,group in gt.groupby('Meal_ID')}
    for refs in [image_refs,text_refs]:
        if not all(math.isfinite(v) and v>=0 for row in refs.values() for v in row.values()):raise ValueError('Invalid reference values')
    retriever=Retriever(corpus)
    retrieval={'image':{c['case_id']:retrieval_for(c,retriever) for c in image_cases},'text':{c['case_id']:retrieval_for(c,retriever) for c in text_cases}}
    missing=sorted(set(int(x) for x in gt['FDC ID'])-set(entries))
    empty=[{'task':task,'case_id':cid,'query':g['query']} for task,items in retrieval.items() for cid,groups in items.items() for g in groups if not g['candidates']]
    out.mkdir(parents=True,exist_ok=False)
    save(out/'inference_inputs.json',{'image':image_cases,'text':text_cases})
    save(out/'retrieval.json',retrieval)
    save(out/'corpus.json',corpus)
    save(out/'evaluation_references.json',{'image':image_refs,'text':text_refs})
    save(out/'preparation_report.json',{'source_sha256':sources,'images':20,'questions':50,'corpus_rows':len(corpus_frame),'unique_fdc_entries':len(corpus),'missing_exact_image_reference_fdc_ids':missing, 'known_reference_metadata_issue':supplement['reference_metadata_issue'],'empty_searches':empty,
        'retrieval':'Query-token coverage followed by BM25 over names; top 3 per food/gram-delimited text mention; fixed generic query expansions; no per-case GT FDC-ID lookup',
        'supplement':supplement, 'supplement_sha256':sha(HERE/'usda_supplement.json'),
        'reference_correction':{'case_id':'MEAL13','food':'Chicken Curry','field':'carbohydrates_g','original':old,'corrected':corrected,'source_fdc_id':2706437,'per_100g':per100},
        'limitations':['50 supplied questions used; project introduction mentions 100, Data section says 50.','Supplied subset expanded by 10 missing relevant reference IDs plus a food-name search result for plain pancakes. MEAL08 reference ID 2708234 is popcorn, so it is not used as a pancake candidate. Reference nutrient totals remain unchanged. All cases search the entire shared corpus by names, not per-case reference IDs. Retrieval can still choose imperfect alternatives.','Baseline/CoT prompt asks for USDA basis but has no external retrieval; USDA fidelity cannot be verified from totals alone.','Existing ground-truth values otherwise retained, not independently lab-validated.']})
    print(f'PREPARED: 20 images, 50 questions, {len(corpus)} unique USDA entries.')
    print(f'Missing exact image-reference FDC IDs: {len(missing)}; empty searches: {len(empty)}')
    print('Prepared data:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path.home()/'diabetes-food');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.project,a.out)
