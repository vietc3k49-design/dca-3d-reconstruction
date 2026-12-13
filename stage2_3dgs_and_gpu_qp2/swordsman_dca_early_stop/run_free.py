"""Swordsman fixed-budget Brush selection experiment. No concurrent training and validation."""
from pathlib import Path
import csv,json,os,hashlib,subprocess,sys,time,re,shutil,math
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import compare_three as prev
from compare_three import SRC,put
import run_swordsman_adaptive_brush as base
import torch
S=base.scene
EXE=Path(os.environ.get('BRUSH_DIAG_EXE','brush_diag_experiment.exe'))
MODES=('free',)
PROTOCOL=json.loads((P.parent/'benchmark/protocol.json').read_text())
T=PROTOCOL['validation_target']
LIMITS=dict(foreground_psnr_db=T['foreground_psnr_db']-.1,alpha_iou=T['alpha_iou']-.005,foreground_edge_mae=T['foreground_edge_mae']*1.02)
def passes(v):
    return all(v[k]<=bound if k=='foreground_edge_mae' else v[k]>=bound for k,bound in LIMITS.items())
def sha(f):
    with f.open('rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()
@torch.no_grad()
def score(f,views):
    _,p,sh=base.unpack(f)
    result=S.measure(p,None,sh,views,768)
    torch.cuda.synchronize()
    assert len(result['per_view'])==5 and all(math.isfinite(x) for x in result['mean'].values())
    return result
def arguments(d,steps):
    return [str(EXE),str(SRC),'--total-steps',str(steps),'--growth-stop-iter',str(steps+75),'--refine-every','75',
          '--growth-grad-threshold','0.0000070','--lr-mean','2.6e-5',
          '--lr-mean-end','7.0e-7','--lr-scale-end','3.0e-3','--lr-coeffs-dc','2.8e-3','--sh-degree','3',
          '--max-resolution','1536','--match-alpha-weight','0.25','--seed','42',
          '--export-every','75','--export-path',str(d),'--export-name','step_{iter}.ply']
def fresh_attempt(root,mode):
    base_store=EXE.parent.parent/'checkpoints'/root.name
    name,n=mode,0
    while (root/name).exists() or (base_store/name).exists():
        n+=1
        name=f'{mode}_retry{n}'
    d,store=root/name,base_store/name
    d.mkdir()
    store.mkdir(parents=True)
    return d,store
def arm(root,mode,steps,views):
    d,store=fresh_attempt(root,mode)

    log=d/'timing.csv'
    env={k:v for k,v in os.environ.items() if not k.startswith('BRUSH_')}
    env.update(BRUSH_SELECT=mode,BRUSH_DRAW_SEED='42',BRUSH_DIAG_BENCH='adam',BRUSH_PAIRED_LOG=str(log),BRUSH_EVAL_SYNC=str(d),RUST_LOG='info')

    args=arguments(store,steps)
    put(d/'run.json',dict(args=args,env={k:v for k,v in env.items() if k.startswith('BRUSH_')}))
    rows=[]
    print('START',mode,time.ctime(),flush=True)
    with (d/'train.log').open('w') as stream:
        t0=time.perf_counter()
        proc=subprocess.Popen(args,cwd=d,env=env,stdout=stream,stderr=subprocess.STDOUT)
        try:
            for step in range(75,steps+1,75):
                begin=time.perf_counter()
                while True:
                    if proc.poll() is not None:raise RuntimeError((mode,proc.returncode,(d/'train.log').read_text(errors='replace')[-1200:]))
                    if time.perf_counter()-begin>300:raise TimeoutError((mode,step))
                    if log.exists():
                        text=log.read_text()
                        if text.endswith('\n'):
                            lines=text.splitlines()
                            if lines and lines[-1].startswith(f'checkpoint,{step},') and len(lines[-1].split(','))==4:break
                    time.sleep(.04)
                before=time.perf_counter()
                _,_,loop,n=lines[-1].split(',')
                pauses=sum(float(x.split(',')[2]) for x in lines if x.startswith('eval_wait,'))
                ply=store/f'step_{step:0{len(str(steps))}d}.ply'
                assert base.read_complete(ply),ply
                v=score(ply,views)
                end=time.perf_counter()
                m=v['mean']
                row=dict(mode=mode,step=step,N=int(n),wall_s=end-t0,train_export_s=float(loop)-pauses,
                         eval_s=end-before,passed=passes(m),**m)
                rows.append(row)
                put(d/f'val_{step}.json',v)
                with (d/'curve.csv').open('a',newline='') as out:
                    w=csv.DictWriter(out,fieldnames=row)
                    if len(rows)==1:w.writeheader()
                    w.writerow(row)
                print(mode,step,n,round(end-t0,2),round(m['foreground_psnr_db'],4),row['passed'],flush=True)
                (d/f'ack_{step}').touch(exist_ok=False)
            assert proc.wait(timeout=90)==0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    cams,checks=prev.read_log(log)
    assert len(cams)==steps and len(checks)==len(rows)
    records=re.findall(r'PHASEA,(\d+),(\d+),(\d+),(\d+),(\d+)',(d/'train.log').read_text(errors='replace'))
    assert [int(r[0]) for r in records]==list(range(75,steps,75)),records
    purge=re.findall(r'PHASECOUNT,(\d+),(\d+),(\d+)',(d/'train.log').read_text(errors='replace'))
    assert len(records)==len(purge)
    for i,((it,_,_,actual,_),(t,pruned,added)) in enumerate(zip(records,purge)):
        assert it==t and (int(added)-int(pruned))==int(actual)==rows[i+1]['N']-rows[i]['N'], (it,pruned,added,actual)

    (root/mode).mkdir(exist_ok=True)
    assert all(int(k)<=int(e) for it,e,req,k,us in records)
    if steps==3000:assert cams==prev.read_log(P/'full01/brush/timing.csv')[0]
    growth=rows[-1]['N']/rows[-6]['N']-1 if len(rows)>=6 else None
    print('LAST5',growth,flush=True)
    put(root/mode/'done.json',dict(last5_growth=growth,directory=d.name,store=str(store),first=next((r for r in rows if r['passed']),None),last=rows[-1],refines=records))
def main():
    root=P/sys.argv[1]
    steps=int(sys.argv[2])
    assert steps>=300 and steps%75==0
    assert prev.hash_files()==PROTOCOL['source_sha256']
    train,val,test,_=S.records()
    assert len(train)==36 and len(test)==len(val)==5
    views=S.images(val,768)
    spec=dict(steps=steps,plateau='absolute net growth below 1% over last 5 active cycles',limits=LIMITS,train=[(n,sha(f)) for n,f,_ in train],validation=[(n,sha(f)) for n,f,_ in val],
        exe=sha(EXE),interval=75,clock='process launch through completed validation; trainer blocked per export',seed=42)
    if root.exists():assert json.loads((root/'protocol.json').read_text())==json.loads(json.dumps(spec))
    else:
        root.mkdir()
        put(root/'protocol.json',spec)
    # Warm up evaluation kernels before the clock starts.
    ref=score(P.parent/'benchmark/adam/step_2400.ply',views)
    assert abs(ref['mean']['foreground_psnr_db']-23.55018756)<0.001
    for mode in MODES:
        if not (root/mode/'done.json').exists():arm(root,mode,steps,views)
    assert prev.hash_files()==PROTOCOL['source_sha256']
if __name__=='__main__':main()
