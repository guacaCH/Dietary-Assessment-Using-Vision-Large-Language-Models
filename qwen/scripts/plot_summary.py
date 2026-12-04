"""Plot the frozen final summaries; no new grading or model inference."""
import argparse
from pathlib import Path
from shared import ROOT,load
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise SystemExit('Output exists; choose a fresh directory.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
summary=load(ROOT/'analysis/final_summary/summary.json');a.output.mkdir(parents=True)
for task in sorted({s['task'] for s in summary}):
    rows=[s for s in summary if s['task']==task];labels=[s['condition'].replace('cot_','').replace('_',' ') for s in rows]
    if task.startswith(('01','02')):
        fig,ax=plt.subplots(figsize=(9,4));ax.bar(labels,[s['f1'] for s in rows],color='#3246a8');ax.set_ylim(0,1);ax.set_ylabel('Micro F1');ax.set_title(task.replace('_',' '));ax.tick_params(axis='x',rotation=25)
    else:
        fig,axs=plt.subplots(2,2,figsize=(13,9))
        for ax,field in zip(axs.flat,['energy_kcal','carbohydrates_g','protein_g','fat_g']):
            ax.bar(range(len(rows)),[s['metrics'][field]['mae'] for s in rows],color=['#648b28' if s['condition'].endswith('_rag') else '#3246a8' for s in rows])
            ax.set_xticks(range(len(rows)),[f'{label}\n{s["valid_cases"]}/{s["cases"]}' for label,s in zip(labels,rows)],rotation=55,ha='right');ax.set_ylabel('MAE (kcal)' if field=='energy_kcal' else 'MAE (g)');ax.set_title(field.replace('_',' '))
        fig.suptitle(task.replace('_',' ')+' — valid / expected cases shown')
    fig.tight_layout();fig.savefig(a.output/(task+'.png'),dpi=180);plt.close(fig)
print(a.output)
