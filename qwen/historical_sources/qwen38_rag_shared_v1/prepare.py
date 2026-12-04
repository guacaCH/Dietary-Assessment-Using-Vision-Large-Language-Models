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

def build_context(index_path, inputs, original_protocol):
    corpus = read_index(index_path)
    retriever = Retriever(corpus)
    retrieval = {task: {case['case_id']: retrieval_for(case, retriever) for case in inputs[task]}
                 for task in ('image', 'text')}
    empty = [(task, cid, group['query']) for task, cases in retrieval.items()
             for cid, groups in cases.items() for group in groups if not group['candidates']]
    if empty: raise ValueError('No retrieval candidates for: ' + repr(empty))
    protocol = dict(original_protocol)
    for k in ['corpus_note', 'retrieval_method', 'method', 'scope', 'input_sha256']:
        protocol.pop(k, None)
    protocol.update({
        'experiment_version': 'shared_fdc_index_v1',
        'scope': '20 image nutrient cases and 50 text nutrient cases; CoT+RAG only',
        'corpus_file': 'fdc_index.csv', 'corpus_sha256': sha(index_path),
        'corpus_entries': len(corpus), 'corpus_supplements_used': False,
        'retrieval_method': 'Existing deterministic query-token coverage then BM25; top 3 per name query; no per-meal reference-ID lookup',
        'query_policy': 'Image correct food labels with existing fixed name expansions; text mentions extracted around supplied gram quantities',
        'nutrient_basis': 'per 100 g, interpreting the supplied FNDDS nutrient index; no per-meal totals in retrieval',
        'gemma_equivalence_verified': False,
        'gemma_alignment_basis': 'User reports that the colleague aligned the remaining protocol with Qwen; no independent code/context audit available.',
        'gemma_equivalence_note': 'Shared CSV only. Historical Gemma search algorithm, selected entries and prompts have not been supplied. Compare actual frozen contexts before claiming equivalence.',
        'image_system_instruction': SYSTEM, 'image_final_output_instruction': FINAL,
        'text_system_instruction': None,
        'output_policy': 'Image retains V2 system/final JSON instructions; text retains original no-system RAG prompt. Native thinking remains off; 256 tokens; no retries.',
        'method': 'New corpus-only source experiment, retaining prior retrieval algorithm and modality-specific prompts except the context source description. Both models can consume the exported frozen messages.',
    })
    messages = {}; contexts = {}
    for task in ('image', 'text'):
        messages[task] = {}; contexts[task] = {}
        for case in inputs[task]:
            cid = case['case_id']
            if task == 'image':
                base = protocol['image_prompt_template'].format(foods=json.dumps(case['foods'], ensure_ascii=False))
            else: base = protocol['text_prompt_template'].format(question=case['question'])
            contexts[task][cid] = context(retrieval[task][cid])
            prompt = protocol['cot_instruction'] + '\n\n' + base + '\n\n' + contexts[task][cid]
            if task == 'image': prompt += '\n\n' + FINAL
            content = ([{'type': 'image'}] if task == 'image' else []) + [{'type': 'text', 'text': prompt}]
            messages[task][cid] = ([{'role': 'system', 'content': SYSTEM}] if task == 'image' else []) + [{'role': 'user', 'content': content}]
    return corpus, retrieval, protocol, contexts, messages

def write_audit(path, retrieval):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(['task', 'case_id', 'query', 'rank', 'fdc_id', 'description', 'energy_kcal_per_100g', 'carbohydrates_g_per_100g', 'protein_g_per_100g', 'fat_g_per_100g'])
        for task, cases in retrieval.items():
            for cid, groups in cases.items():
                for group in groups:
                    for rank, item in enumerate(group['candidates'], 1):
                        writer.writerow([task, cid, group['query'], rank, item['fdc_id'], item['description'], *[item['per_100g'][k] for k in FIELDS]])
