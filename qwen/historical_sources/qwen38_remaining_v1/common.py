import hashlib
import json
import math
import re
from pathlib import Path

FIELDS = ('energy_kcal', 'carbohydrates_g', 'protein_g', 'fat_g')
COT = 'Think step by step before producing your final answer.'

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def reject(value):
    raise ValueError(f'Non-finite JSON number: {value}')

def parse(raw):
    try:
        data=json.loads(raw,parse_constant=reject); status='direct_json'
    except ValueError:
        fence=re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```',raw.strip(),re.S|re.I)
        if not fence: return None,'invalid_json',False
        try:
            data=json.loads(fence[1].strip(),parse_constant=reject);status='json_after_removing_fence'
        except ValueError:return None,'invalid_json',False
    good=(isinstance(data,dict) and set(data)==set(FIELDS) and all(
        type(v) in (int,float) and math.isfinite(v) and v>=0 for v in data.values()))
    return (data if good else None),status,good

STOP=set('a an the of with and or from for in to as no nfs ns whole made prepared'.split())

def words(text):
    text=text.lower().replace('doughnut','donut')
    tokens=re.findall(r'[a-z0-9]+',text)
    return [w[:-1] if len(w)>4 and w.endswith('s') else w for w in tokens if w not in STOP]

class Retriever:
    """Deterministic BM25 search over food names only; no answer/GT access."""
    def __init__(self, corpus):
        from collections import Counter
        self.corpus=corpus
        self.docs=[Counter(words(x['description'])) for x in corpus]
        self.lengths=[sum(x.values()) for x in self.docs]
        self.avg=sum(self.lengths)/len(self.lengths)
        self.df=Counter(w for d in self.docs for w in d)
    def search(self, query, top_k=3):
        terms=set(words(query)); scored=[]; n=len(self.docs)
        for item,doc,length in zip(self.corpus,self.docs,self.lengths):
            score=0.0
            for term in terms:
                freq=doc.get(term,0)
                if freq:
                    idf=math.log(1+(n-self.df[term]+0.5)/(self.df[term]+0.5))
                    score+=idf*freq*2.5/(freq+1.5*(0.25+0.75*length/self.avg))
            if score>0:
                scored.append({**item,'query_token_coverage':round(len(terms & set(doc))/len(terms),6),'retrieval_score':round(score,6)})
        return sorted(scored,key=lambda x:(-x['query_token_coverage'],-x['retrieval_score'],x['fdc_id']))[:top_k]

def text_queries(question):
    # All supplied questions use gram amounts. Keep original question untouched.
    matches=list(re.finditer(r'\b\d+(?:[.,]\d+)?\s*g\b',question,re.I))
    if not matches: return [question]
    result=[]
    for i,m in enumerate(matches):
        end=matches[i+1].start() if i+1<len(matches) else len(question)
        part=question[m.end():end].strip(' ,.;')
        part=re.sub(r'\s+(?:for (?:dinner|lunch|breakfast|a snack)|as a quick snack)$','',part,flags=re.I)
        part=re.sub(r'(?:,?\s+)?(?:and|with|and paired it with)$','',part,flags=re.I).strip(' ,.;')
        result.append(part)
    return result

# Generic spelling/word-order expansions only; never map a meal ID to its GT FDC ID.
ALIASES={
    'Cheddar Cheese (Cubes)':'Cheddar cheese',
    'Rice':'rice cooked',
    'Pasta':'pasta cooked',
    'Pancake':'pancakes plain',
    'Bread, pita, whole wheat':'bread pita whole wheat',
    'Bran Muffin':'muffin bran',
    'Red Grapes':'grapes raw',
    'Grilled Chicken breast':'chicken breast grilled',
    'Fish Patty':'fish cake patty',
    'Roll, white, hard (bread roll)':'roll white hard',
    'Mashed Potato':'potato mashed',
    'Mashed Potato with gravy':'potato mashed gravy',
    'Donut with chocolate icing':'doughnut chocolate icing',
    'Lasagna( with meat )':'lasagna meat',
    'Scrambled Egg':'egg scrambled',
    'Stew (beef/pork)':'stew beef pork',
}

def retrieval_for(case, retriever):
    queries=([ALIASES.get(f,f) for f in case['foods']] if 'foods' in case else text_queries(case['question']))
    return [{'query':q,'candidates':retriever.search(q)} for q in queries]

def context(groups):
    lines=['USDA FoodData Central reference candidates from the project CSV and documented official API supplement.',
           'All energy and macronutrient values below are PER 100 GRAMS, not per serving.',
           'Search results are candidates, not guaranteed exact food matches.']
    for group in groups:
        lines.append('\nSearch: '+group['query'])
        if not group['candidates']:lines.append('No entry found in this limited subset.')
        for entry in group['candidates']:
            vals=entry['per_100g']
            lines.append(f"FDC {entry['fdc_id']}: {entry['description']} | "
                         f"{vals['energy_kcal']} kcal; carbohydrates {vals['carbohydrates_g']} g; "
                         f"protein {vals['protein_g']} g; fat {vals['fat_g']} g")
    lines.append('\nUse suitable supplied entries for the nutrient calculations. '
                 'Do not treat a search candidate as proof of food identity. '
                 'Scale per-100-g values to the portion amounts and sum across the meal. '
                 'Return only the requested total-nutrition JSON.')
    return '\n'.join(lines)
