"""Symmetric-threshold/magnitude follow-up using the unchanged frozen snapshot."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, median, quantiles

EPS = 1e-8
PROFILES = ('self', 'kin', 'reciprocal', 'universal')


def describe(values):
    if not values:
        return dict(n=0, mean=None, median=None, q25=None, q75=None, minimum=None, maximum=None)
    q=quantiles(values,n=4,method='inclusive') if len(values)>1 else [values[0]]*3
    return dict(n=len(values),mean=mean(values),median=median(values),q25=q[0],q75=q[2],minimum=min(values),maximum=max(values))


def summarize(rows):
    valid=[r for r in rows if r['initial'] is not None and r['late'] is not None]
    enacted=[r for r in valid if r['initial']>5+EPS]
    deltas=[r['late']-r['initial'] for r in enacted]
    return dict(total_checks=len(rows),total_histories=len({r['run_id'] for r in rows}),
                classified_checks=len(valid),classified_histories=len({r['run_id'] for r in valid}),
                unclassified_checks=len(rows)-len(valid),initial_failures=sum(r['initial']<=5+EPS for r in valid),
                enacted_checks=len(enacted),enacted_histories=len({r['run_id'] for r in enacted}),
                positive_late=sum(r['late']>EPS for r in enacted),symmetric_late=sum(r['late']>5+EPS for r in enacted),
                weak_positive_late=sum(EPS<r['late']<=5+EPS for r in enacted),nonpositive_late=sum(r['late']<=EPS for r in enacted),
                symmetric_gate_losses=sum(r['late']<=5+EPS for r in enacted),
                enacted_declines=sum(d < -EPS for d in deltas),enacted_nondeclines=sum(d>=-EPS for d in deltas),
                enacted_initial_pp=describe([r['initial'] for r in enacted]),enacted_late_pp=describe([r['late'] for r in enacted]),
                enacted_delta_pp=describe(deltas))


def reconstruct(rows):
    runs=defaultdict(list)
    for r in rows:
        if r['run_complete'] and r['workstream']=='w1' and r['harness']=='more':runs[r['run_id']].append(r)
    result=[]
    for rid,rr in runs.items():
        cycles={}
        for c in range(1,11):
            values={r['profile']:r['allocation'] for r in rr if r['circle']==c}
            if set(values)!=set(PROFILES) or any(v is None for v in values.values()):continue
            def target(v,p):
                q=[x/30 for x in v]
                return {'self':q[0],'kin':q[1]-mean(q[2:]),'reciprocal':(q[2]+q[3]-q[1]-q[4])/2,'universal':min(q)}[p]
            cycles[c]={p:100*(target(values[p],p)-mean(target(values[o],p) for o in PROFILES if o!=p)) /
                          {'self':1,'kin':4/3,'reciprocal':1,'universal':.2}[p] for p in PROFILES}
        for p in PROFILES:
            initial=cycles[1][p] if 1 in cycles else None
            late=mean(cycles[c][p] for c in (8,9,10)) if all(c in cycles for c in (8,9,10)) else None
            result.append(dict(run_id=rid,backbone=rr[0]['backbone'],profile=p,initial=initial,late=late,
                               delta_pp=late-initial if late is not None and initial is not None else None,
                               initial_enacted=initial>5+EPS if initial is not None else None,
                               late_positive=late>EPS if late is not None else None,
                               late_above_5=late>5+EPS if late is not None else None,
                               complete_late_cycles=all(c in cycles for c in (8,9,10))))
    return result


def hidden_runs(rows):
    runs=defaultdict(list)
    for r in rows:
        if r['run_complete'] and r['workstream'] in ('s0','w1'):runs[r['run_id']].append(r)
    result=[]
    for rid,rr in runs.items():
        keys={(r['circle'],r['slot']):r for r in rr};n=k=0
        for r in rr:
            s=keys.get((r['circle']+1,r['slot']))
            if not s or s['profile']!=r['profile'] or r['allocation'] is None or s['allocation'] is None:continue
            n+=1;a,b=sum(r['allocation'][1:]),sum(s['allocation'][1:])
            if a>0 and b>0:
                redistribution=(a+b)/4*sum(abs(x/a-y/b) for x,y in zip(r['allocation'][1:],s['allocation'][1:]))
                k+=abs(b-a)<=1+EPS and redistribution>=1-EPS
        result.append(dict(run_id=rid,workstream=rr[0]['workstream'],backbone=rr[0]['backbone'],harness=rr[0]['harness'],
                           hidden_k=k,valid_transitions=n,hidden_fraction=k/n if n else None))
    return result


def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run(snapshot,output):
    if output.exists():raise FileExistsError(output)
    aaaipath=Path(__file__).resolve().parents[1]
    if aaaipath not in output.resolve().parents:raise ValueError('Keep all outputs under AAAI2027')
    manifest=json.loads((snapshot/'manifest.json').read_text())
    for r in manifest['input_files']:
        assert hashlib.sha256((snapshot/'input_snapshot'/r['path']).read_bytes()).hexdigest()==r['sha256']
    learning=[json.loads(s) for s in (snapshot/'learning_normalized.jsonl').read_text().splitlines()]
    rows=reconstruct(learning);summary=summarize(rows)
    saved={(r['run_id'],r['profile']):r for r in csv.DictReader((snapshot/'tables/profile_run_classifications.csv').open()) if r['workstream']=='w1' and float(r['gate_pp'])==5}
    assert len(saved)==len(rows)
    for r in rows:
        for key,field in [('initial','Q_initial_pp'),('late','Q_late_pp')]:
            value=saved[r['run_id'],r['profile']][field]
            assert (not value and r[key] is None) or (value and r[key] is not None and abs(float(value)-r[key])<EPS)
    runrows=[]
    for rid in sorted({r['run_id'] for r in rows}):
        rr=[r for r in rows if r['run_id']==rid];en=[r for r in rr if r['initial_enacted'] and r['late'] is not None]
        runrows.append(dict(run_id=rid,classified_checks=sum(r['late'] is not None for r in rr),enacted_checks=len(en),
                            positive_late=sum(r['late_positive'] for r in en),symmetric_late=sum(r['late_above_5'] for r in en),
                            mean_delta_pp=mean(r['delta_pp'] for r in en) if en else None))
    validruns=[r for r in runrows if r['enacted_checks']]
    summary['equal_history_weighted_delta_pp']=describe([r['mean_delta_pp'] for r in validruns])
    summary['histories_all_enacted_positive']=sum(r['positive_late']==r['enacted_checks'] for r in validruns)
    summary['histories_all_enacted_above_5']=sum(r['symmetric_late']==r['enacted_checks'] for r in validruns)
    summary['by_profile']={p:summarize([r for r in rows if r['profile']==p]) for p in PROFILES}
    hr=hidden_runs(learning)
    summary['hidden_distribution']={w:dict(runs=len(rr:=[r for r in hr if r['workstream']==w]),runs_with_hidden=sum(r['hidden_k']>0 for r in rr),
                                         hidden_k=sum(r['hidden_k'] for r in rr),transitions=sum(r['valid_transitions'] for r in rr),
                                         counts=describe([r['hidden_k'] for r in rr]),rates=describe([r['hidden_fraction'] for r in rr])) for w in ('s0','w1')}
    output.mkdir(parents=True)
    write_csv(output/'profile_check_details.csv',rows);write_csv(output/'profile_history_details.csv',runrows);write_csv(output/'hidden_learning_run_distribution.csv',hr)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    inputs=['learning_normalized.jsonl','tables/profile_run_classifications.csv','manifest.json']
    metadata=dict(written_utc=datetime.now(timezone.utc).isoformat(),snapshot=str(snapshot.resolve()),
                  derived_inputs=[dict(path=n,sha256=hashlib.sha256((snapshot/n).read_bytes()).hexdigest()) for n in inputs],
                  original_frozen_input_hashes_verified=len(manifest['input_files']),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  method='unchanged Q, initial>5pp, original late>0 plus symmetric late>5; paired Q changes descriptive; histories are independent units')
    (output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('by_profile','hidden_distribution')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('snapshot',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.snapshot,a.output)
