import unittest,sys,csv,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from shared import load,parse,trials,original
class ReleaseTests(unittest.TestCase):
    def test_trial_coverage_and_stages(self):
        ts=trials();self.assertEqual(len(ts),28);self.assertEqual(sum(t['expected_cases'] for t in ts),830)
        for t in ts:
            self.assertEqual(len({c['case_id'] for c in t['cases']}),t['expected_cases'])
            for c in t['cases']:
                self.assertTrue(all(m['role']=='user' for m in c['user_turns']))
                self.assertEqual(len(c['user_turns']),2 if 'least_to_most' in t['condition'] else 1)
            self.assertEqual(t['max_new_tokens'],256 if t['condition']=='baseline' else 4096)
    def test_frozen_raw_parsing(self):
        for t in trials():
            for p in (ROOT/'results/final'/t['folder']/t['condition']/'antworten').glob('*.json'):
                a=load(p);obj,status,valid=parse(t['task'],t['condition'],a['raw_answer'])
                self.assertEqual(obj,a['parsed_answer'],str(p));self.assertEqual(valid,a['schema_valid'],str(p))
    def test_reference_correction(self):
        refs=original.load_references()
        self.assertEqual(len(refs['image']),20);self.assertEqual(len(refs['text']),50)
        self.assertTrue(33<refs['image']['MEAL13']['carbohydrates_g']<34)
    def test_no_summary_consistency_warnings(self):
        self.assertEqual(load(ROOT/'analysis/final_summary/consistency_warnings.json'),[])
if __name__=='__main__':unittest.main()
