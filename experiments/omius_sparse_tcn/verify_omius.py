"""Check the frozen aggregate. Optionally recompute from a private predictions_omius.csv."""
import csv, math, sys, hashlib
from pathlib import Path
from statistics import fmean
from collections import defaultdict
base=Path(__file__).resolve().parent
def check(ok,desc):
    if not ok:raise ValueError(desc)
methods=('TCN','GRUFull','TCN_Sparse5')
def load(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def evaluate(rows):
    seen=set();people=set();trials={};ids=set()
    check(len(rows)==160,'point count')
    for r in rows:
        p,c,t=r['Participant'],r['Condition'],float(r['minute'])
        check(c in ('OH','SH') and t in range(0,71,10) and (p,c,t) not in seen,'endpoint')
        seen.add((p,c,t));people.add(p);ids.add(r['source_excel_row'])
        check(trials.setdefault((p,c),r['trial'])==r['trial'],'trial identity')
        check(all(math.isfinite(float(r[k])) for k in (*methods,'Corerectal')),'nonfinite')
    check(len(people)==10 and len(ids)==160 and len(set(trials.values()))==20,'support')
    for arm in ['OH','SH','both']:
        for m in methods:
            e=defaultdict(list)
            for r in rows:
                if arm in (r['Condition'],'both'):e[r['Participant']].append(float(r[m])-float(r['Corerectal']))
            yield (arm,m),[fmean(fn(z) for z in e.values()) for fn in (lambda z:fmean(map(abs,z)),lambda z:math.sqrt(fmean(x*x for x in z)),fmean)]
def main():
    ref=load(base/'reference_summary.csv')
    index={(r['condition'],r['method']):r for r in ref}
    check(len(index)==len(ref)==9,'duplicate or missing rows')
    for c in ['OH','SH','both']:
        for m in methods:
            r=index[c,m];check(int(r['people'])==10 and int(r['points'])==(160 if c=='both' else 80),'denominators')
            for k in ['MAE','RMSE','bias']:check(math.isfinite(float(r[k])),k)
            if c=='both':
                for k in ['MAE','bias']:
                    check(abs(float(r[k])-fmean(float(index[a,m][k]) for a in ['OH','SH']))<1e-12,k)
                print(m,format(float(r['MAE']),'.3f'))
    canon='\n'.join(','.join(r[k] for k in ['condition','method','MAE','RMSE','bias','people','points']) for _,r in sorted(index.items()))
    check(hashlib.sha256(canon.encode()).hexdigest()=='51eb1ed1bd0c2803269d845e3a315071cbcf45bdb29c4f013d06def15983076e','aggregate changed')
    print('PASS: frozen aggregate and keys')
    if len(sys.argv)>1:
        for key,v in evaluate(load(sys.argv[1])):
            for k,x in zip(['MAE','RMSE','bias'],v):check(abs(x-float(index[key][k]))<1e-10,(key,k))
        print('PASS: all 27 metrics from private predictions')
if __name__=='__main__':main()