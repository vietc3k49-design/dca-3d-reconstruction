from run_free import *
from early_stop import check,rmse
def arm(root,mode,steps,views):
    d,store=root/mode,root/'exports'
    d.mkdir()
    store.mkdir()
    errors=[]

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
                errors.append(rmse(v['per_view']))
                delta,streak,stop=check(errors)
                row.update(rmse255=errors[-1],relative_change=delta,streak=streak,stop=stop)
                rows.append(row)
                put(d/f'val_{step}.json',v)
                with (d/'curve.csv').open('a',newline='') as out:
                    w=csv.DictWriter(out,fieldnames=row)
                    if len(rows)==1:w.writeheader()
                    w.writerow(row)
                print(mode,step,n,round(end-t0,2),round(m['foreground_psnr_db'],4),errors[-1],streak,flush=True)
                if stop:
                    proc.terminate()
                    proc.wait(timeout=30)
                    break
                (d/f'ack_{step}').touch(exist_ok=False)
            else:
                if proc.wait(timeout=90)!=0:raise RuntimeError(proc.returncode)
            elapsed=time.perf_counter()-t0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    steps=rows[-1]['step']
    best=min(rows,key=lambda r:r['rmse255'])
    src=store/f"step_{best['step']:04d}.ply"
    p=root/'best.ply'
    shutil.copyfile(src,p)
    assert sha(src)==sha(p)
    put(d/'result.json',dict(best=best,last=rows[-1],elapsed=elapsed,sha256=sha(p)))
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
    assert cams==prev.read_log(P/'free_long/free/timing.csv')[0][:steps]
    growth=rows[-1]['N']/rows[-6]['N']-1 if len(rows)>=6 else None
    print('LAST5',growth,flush=True)
    put(root/mode/'done.json',dict(last5_growth=growth,directory=d.name,store=str(store),first=next((r for r in rows if r['passed']),None),last=rows[-1],refines=records))
def main():
    root=P/sys.argv[1]
    steps=6000
    assert steps>=300 and steps%75==0
    assert prev.hash_files()==PROTOCOL['source_sha256']
    train,val,test,_=S.records()
    assert len(train)==36 and len(test)==len(val)==5
    views=S.images(val,768)
    spec=dict(steps=steps,plateau='abs(mean foreground RMSE ratio - 1) < 0.02 over 375 steps, three consecutive checks',limits=LIMITS,train=[(n,sha(f)) for n,f,_ in train],validation=[(n,sha(f)) for n,f,_ in val],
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
    result=json.loads((root/'free/result.json').read_text())
    last=result['best']
    print(result,flush=True)
    p=root/'best.ply'

    title=f"Swordsman 36 | DCA Best | {last['step']} steps | {last['N']:,} splats"
    f=root/'DCA_best.html'
    S.build_viewer(p,S.SPARSE,S.IMAGE_DIR,None,None,f.with_suffix('.splat'),f,min_opacity=0.,verify_psnr=False)
    s=re.sub('<title>.*?</title>',f'<title>{title}</title>',f.read_text(encoding='utf8'))
    f.write_text(s.replace('</body>',f'<div style="position:fixed;right:12px;bottom:12px;color:white;background:#162437;padding:9px;pointer-events:none">{title}</div></body>'),encoding='utf8')
    print(f)
if __name__=='__main__':main()
