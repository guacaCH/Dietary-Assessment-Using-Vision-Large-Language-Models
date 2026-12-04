import csv
import json
import math
from pathlib import Path
from common import FIELDS, Retriever, context, load, retrieval_for, save, sha

SYSTEM = ('You are a nutrition estimation assistant. Your entire response must be a single '
          'valid JSON object containing exactly four numeric fields: energy_kcal, '
          'carbohydrates_g, protein_g, fat_g. Do not output explanations, intermediate '
          'calculations, reasoning, headings, Markdown fences, or any text outside the JSON object.')
FINAL = ('FINAL OUTPUT REQUIREMENT: Output only the four total nutrient estimates as one JSON object. '
         'Start your response with { and end it with }. Do not write out the step-by-step analysis '
         'or any calculations. All four values must be non-negative JSON numbers.')

def read_index(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'fdc_id', 'data_type', 'description', 'energy_source', *FIELDS}
        if not required <= set(reader.fieldnames or []):
            raise ValueError('Unexpected FDC index columns')
        result = []; seen = set()
        for rownum, row in enumerate(reader, 2):
            fid = int(row['fdc_id'])
            if fid in seen: raise ValueError(f'Duplicate FDC ID {fid}')
            seen.add(fid)
            values = {k: float(row[k]) for k in FIELDS}
            if not row['description'].strip() or not all(math.isfinite(v) and v >= 0 for v in values.values()):
                raise ValueError(f'Invalid index row {rownum}')
            result.append({'fdc_id': fid, 'description': row['description'],
                           'data_type': row['data_type'], 'energy_source': row['energy_source'],
                           'per_100g': values})
    if not result: raise ValueError('Empty index')
    return sorted(result, key=lambda x: x['fdc_id'])

def norm(text):
    import re
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))

FALLBACKS = {
    norm('Tofu, extra firm, prepared with nigari'): ('Soybean curd', 'Generic tofu; firmness and nigari preparation not matched.'),
    norm('THAI COCONUT CURRY CHICKEN'): ('Chicken curry', 'Generic chicken curry; Thai/coconut composition not matched.'),
}

def read_categories(path, inputs):
    from collections import Counter
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f, delimiter=';'))
    groups = {}
    for row in rows:
        cid = row['Meal_ID'].strip().upper()
        row = {k: v.strip() for k, v in row.items()}
        if not row['USDA Entry']: raise ValueError('Missing USDA Entry: ' + cid)
        groups.setdefault(cid, []).append(row)
    if set(groups) != {c['case_id'] for c in inputs['image']}:
        raise ValueError('Category file meal IDs differ from image inputs')
    for case in inputs['image']:
        if Counter(norm(r['Food']) for r in groups[case['case_id']]) != Counter(norm(x) for x in case['foods']):
            raise ValueError('Food label mismatch: ' + case['case_id'])
    return groups

def build_context(index_path, category_path, inputs, original_protocol):
    corpus = read_index(index_path)
    categories = read_categories(category_path, inputs)
    by_name = {}
    for item in corpus: by_name.setdefault(norm(item['description']), []).append(item)
    retriever = Retriever(corpus)
    retrieval = {'image': {}}
    for case in inputs['image']:
        groups = []
        for row in categories[case['case_id']]:
            query = row['USDA Entry']; effective = query; fallback_note = None
            exact = by_name.get(norm(query), [])
            match_type = 'exact_normalized_description'
            if not exact:
                if norm(query) not in FALLBACKS:
                    raise ValueError('Unreviewed missing USDA description: ' + query)
                effective, fallback_note = FALLBACKS[norm(query)]
                exact = by_name.get(norm(effective), [])
                if not exact: raise ValueError('Missing documented generic alternative: ' + effective)
                match_type = 'documented_generic_alternative'
            # Keep top-3 budget; exact normalized description(s) rank before lexical neighbors.
            selected = [dict(x, exact_name_match=True) for x in exact]
            seen = {x['fdc_id'] for x in selected}
            for item in retriever.search(effective, top_k=3):
                if item['fdc_id'] not in seen:
                    selected.append(dict(item, exact_name_match=False)); seen.add(item['fdc_id'])
            groups.append({'food_label': row['Food'], 'query': query,
                           'effective_query': effective, 'match_type': match_type,
                           'fallback_note': fallback_note,
                           'provided_fdc_id_not_used_for_selection': row['FDC ID'],
                           'candidates': selected[:3]})
        retrieval['image'][case['case_id']] = groups
    protocol = dict(original_protocol)
    protocol.update({
        'experiment_version': 'image_rag_usda_names_v2',
        'scope': 'Image nutrient CoT+RAG only; 20 images',
        'corpus_entries': len(corpus), 'corpus_file': 'fdc_index.csv',
        'corpus_sha256': sha(index_path), 'categories_sha256': sha(category_path),
        'corpus_note': 'Only supplied 5431-record index; no supplements.',
        'retrieval_top_k': 3,
        'retrieval_method': 'USDA Entry queries; exact normalized description first, then existing BM25 neighbors. Two explicit generic alternatives for absent descriptions.',
        'method': 'Changed image retrieval queries and exact-first ranking; previous V2 image prompt and generation parameters retained. Not independently verified against Gemma code.',
        'system_instruction': SYSTEM, 'final_output_instruction': FINAL,
        'additional_reference_information': 'USDA Entry descriptions from the supplied category mapping used as retrieval queries; no image weights or reference nutrient totals.',
        'gemma_equivalence_verified': False,
    })
    contexts = {'image': {}}; messages = {'image': {}}
    for case in inputs['image']:
        cid = case['case_id']; groups = retrieval['image'][cid]
        reference_text = context(groups)
        # Missing exact preparations are disclosed to the model, not hidden in the audit.
        for g in groups:
            if g['fallback_note']:
                reference_text += '\nReference limitation for ' + g['query'] + ': ' + g['fallback_note']
        contexts['image'][cid] = reference_text
        base = protocol['image_prompt_template'].format(foods=json.dumps(case['foods'], ensure_ascii=False))
        prompt = protocol['cot_instruction'] + '\n\n' + base + '\n\n' + reference_text + '\n\n' + FINAL
        messages['image'][cid] = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    unique = {g['query']: g for groups in retrieval['image'].values() for g in groups}
    audit = {'unique_descriptions': len(unique),
             'exact_descriptions': sum(g['match_type']=='exact_normalized_description' for g in unique.values()),
             'generic_alternatives': [{k:g[k] for k in ['query','effective_query','fallback_note']} for g in unique.values() if g['fallback_note']],
             'fdc_id_selection_policy': 'Provided IDs are audit metadata only; no ID lookup used for selection.'}
    return corpus, retrieval, protocol, contexts, messages, audit

def write_audit(path, retrieval):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(['case_id','food','USDA_Entry_query','effective_query','match_type','rank','fdc_id','description','note',*FIELDS])
        for cid, groups in retrieval['image'].items():
            for g in groups:
                for rank, item in enumerate(g['candidates'],1):
                    writer.writerow([cid,g['food_label'],g['query'],g['effective_query'],g['match_type'],rank,item['fdc_id'],item['description'],g['fallback_note'] or '',*[item['per_100g'][k] for k in FIELDS]])

