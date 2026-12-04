import argparse
import os
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from common import load, save, sha
from prepare import build_context, write_audit

HERE = Path(__file__).resolve().parent
SOURCE_DEFAULT = 'results/Qwen3.8-27B/Ergaenzung_20261024T091230Z'

def prepare(project, source):
    source = source.resolve()
    inputs = load(source / '_details/prepared/inference_inputs.json')
    original = load(source / '_details/protocol.json')
    expected = load(HERE / 'expected_source.json')
    if sha(HERE / 'fdc_index.csv') != expected['index_sha256']:
        raise ValueError('Index differs from the supplied colleague file')
    if sha(source / '_details/prepared/inference_inputs.json') != expected['inputs_sha256']:
        raise ValueError('Source inference inputs differ from the reviewed 70 cases')
    if sha(source / '_details/protocol.json') != expected['protocol_sha256']:
        raise ValueError('Source protocol differs from the reviewed original')
    if original['max_new_tokens'] != 256 or original['enable_thinking'] is not False:
        raise ValueError('Unexpected generation configuration')
    for task, count in [('image', 20)]:
        if len(inputs[task]) != count or len({c['case_id'] for c in inputs[task]}) != count:
            raise ValueError('Wrong input coverage')
    for case in inputs['image']:
        if sha(project / case['image']) != case['image_sha256']:
            raise ValueError('Image mismatch: ' + case['case_id'])
    receipt = load(project / 'models/Qwen3.8-27B/download_complete.json')
    if receipt['repo'] != original['model'] or receipt['revision'] != original['model_revision']:
        raise ValueError('Model revision mismatch')
    inputs = {'image': inputs['image']}
    if sha(HERE/'food_categories.csv') != expected['categories_sha256']: raise ValueError('Category file changed')
    corpus, retrieval, protocol, contexts, messages, audit = build_context(HERE/'fdc_index.csv', HERE/'food_categories.csv', inputs, original)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root = project / 'results/Qwen3.8-27B' / ('RAG_USDA_Names_v2_' + stamp)
    root.mkdir(parents=True, exist_ok=False)
    prepared = root / '_details/prepared'; prepared.mkdir(parents=True)
    shutil.copytree(HERE, root / '_details/code', ignore=shutil.ignore_patterns('__pycache__', 'last_submission.json'))
    shutil.copy2(HERE/'fdc_index.csv', prepared/'fdc_index.csv')
    shutil.copy2(HERE/'food_categories.csv', prepared/'food_categories.csv')
    save(prepared/'retrieval_review.json', audit)
    shutil.copy2(source/'_details/prepared/evaluation_references.json', prepared/'evaluation_references.json')
    original_report = load(source/'_details/prepared/preparation_report.json')
    save(root/'_details/source_protocol.json', original)
    save(root/'_details/protocol.json', protocol)
    for name, data in [('inference_inputs', inputs), ('retrieval', retrieval), ('corpus', corpus), ('contexts', contexts), ('messages', messages)]:
        save(prepared/(name+'.json'), data)
    report = {
        'images': 20, 'questions': 0, 'unique_fdc_entries': len(corpus), 'empty_searches': 0,
        'reference_correction': original_report['reference_correction'],
        'limitations': [
            'Same supplied FDC CSV as Gemma, but historical Gemma retrieval/prompt equivalence is not verified.',
            'Only supplied index used; no previous 150-entry corpus, supplements or per-case GT FDC-ID lookup.',
            'Name search can return imperfect candidates. Top three are model context, not confirmed correct matches.',
            'Index values interpreted as per 100 g based on FNDDS data convention and supplied record matches.',
            'Reference totals and MEAL13 correction remain unchanged; pancake metadata issue remains documented in the previous run.',
            'Image prompt retains V2 format instructions; no text or baseline reruns.',
            'USDA Entry queries reveal more detailed food descriptions than prior short-label queries.',
            'Tofu and Thai curry use documented generic alternatives, not exact composition matches.',
            '32 of 34 unique descriptions match exactly after normalization; alternatives are disclosed in prompts.'
        ]}
    save(prepared/'preparation_report.json', report)
    write_audit(prepared/'retrieval_candidates.csv', retrieval)
    share = root/'_details/shared_context_for_gemma';share.mkdir()
    for name in ['inference_inputs.json', 'retrieval.json', 'contexts.json', 'messages.json', 'retrieval_candidates.csv', 'fdc_index.csv', 'food_categories.csv', 'retrieval_review.json']:
        shutil.copy2(prepared/name, share/name)
    shutil.copy2(root/'_details/protocol.json', share/'protocol.json')
    shutil.copy2(HERE/'GEMMA_README.txt', share/'README.txt')
    manifest = {str(p.relative_to(root)): sha(p) for p in prepared.iterdir() if p.is_file()}
    manifest['_details/protocol.json'] = sha(root/'_details/protocol.json')
    save(root/'_details/frozen_manifest.json', manifest)
    save(share/'manifest.json', {p.name: sha(p) for p in share.iterdir() if p.is_file()})
    with zipfile.ZipFile(root/'shared_context_for_gemma.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(share.iterdir()): z.write(p, 'shared_context_for_gemma/'+p.name)
    save(root/'_details/provenance.json', {'source_run':str(source), 'corpus_sha256':sha(HERE/'fdc_index.csv'), 'gemma_equivalence_verified':False, 'expected_cases':20})
    print(f'PREPARED: 20 images, {len(corpus)} FDC entries; image CoT+RAG only.', flush=True)
    print('USDA descriptions:', audit['exact_descriptions'], 'exact of', audit['unique_descriptions'], '; generic alternatives:', len(audit['generic_alternatives']), flush=True)
    print('Gemma code equivalence not independently verified.', flush=True)
    print('Ergebnisordner:',root,flush=True)
    return root

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,default=Path.home()/'diabetes-food')
    p.add_argument('--source',type=Path)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();project=a.project.resolve()
    root=prepare(project,a.source or project/SOURCE_DEFAULT)
    if not a.prepare_only:
        (project/'logs').mkdir(exist_ok=True)
        env=dict(os.environ,SUITE_ROOT=str(root))
        result=subprocess.run(['sbatch','--parsable',str(root/'_details/code/run.sbatch')],env=env,text=True,capture_output=True)
        if result.returncode:raise SystemExit('Submission failed: '+result.stderr+'\nPrepared root: '+str(root))
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError(result.stdout)
        data={'job_id':job,'root':str(root)}
        save(root/'_details/submission.json',data);save(HERE/'last_submission.json',data)
        print('Submitted batch job',job)
        print('Status: squeue -j',job)
        print('Log: tail -n 40 ~/diabetes-food/logs/qwen38-rag-usda-names-'+job+'.out')
