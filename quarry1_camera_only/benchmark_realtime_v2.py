import argparse, json, time, math, queue, threading
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

P=np.column_stack
N=1400
W,H=720,540
K=None
Kv=None
cv.setNumThreads(3)
cv.setRNGSeed(42)

def spread(g,p):
    mask=np.full_like(g,255)
    mask[:18]=0; mask[-18:]=0; mask[:,:18]=0; mask[:,-18:]=0
    for x,y in p: cv.circle(mask,(round(float(x)),round(float(y))),9,0,-1)
    rest=max(0,N-len(p))
    s=cv.goodFeaturesToTrack(g,rest,.008,8,mask=mask,blockSize=5) if rest else None
    return np.empty((0,2),np.float32) if s is None else s.reshape(-1,2)

def lk(g,h,p):
    if len(p)<15: return np.zeros(len(p),bool),np.empty((len(p),2),np.float32)
    q,s,_=cv.calcOpticalFlowPyrLK(g,h,p,None,winSize=(25,25),maxLevel=4)
    b,s2,_=cv.calcOpticalFlowPyrLK(h,g,q,None,winSize=(25,25),maxLevel=4)
    ok=(s.ravel()>0)&(s2.ravel()>0)&(np.linalg.norm(b-p,axis=1)<1.0)&(q[:,0]>12)&(q[:,0]<W-12)&(q[:,1]>12)&(q[:,1]<H-12)
    return ok,q

def tri(p,q,R0,t0,R,t,minang=.65):
    if len(p)<8: return np.empty((0,3)),np.zeros(len(p),bool)
    raw=cv.triangulatePoints(K@P([R0,t0]),K@P([R,t]),p.T.astype(float),q.T.astype(float)).T
    X=raw[:,:3]/np.where(abs(raw[:,3:])<1e-12,1e-12,raw[:,3:])
    X0=X@R0.T+t0; X1=X@R.T+t
    z0=X0[:,2]; z1=X1[:,2]
    C0=-R0.T@t0; C1=-R.T@t
    b0=X-C0; b1=X-C1
    cos=np.sum(b0*b1,axis=1)/np.maximum(np.linalg.norm(b0,axis=1)*np.linalg.norm(b1,axis=1),1e-10)
    d0=X0@K.T; d1=X1@K.T
    e0=np.linalg.norm(d0[:,:2]/np.maximum(z0[:,None],1e-10)-p,axis=1)
    e1=np.linalg.norm(d1[:,:2]/np.maximum(z1[:,None],1e-10)-q,axis=1)
    ok=(z0>0)&(z1>0)&(cos<np.cos(np.deg2rad(minang)))&(e0<1.7)&(e1<1.7)
    return X,ok

def pose(q,X):
    valid=np.isfinite(X[:,0])
    if valid.sum()<24: return None
    vec=np.flatnonzero(valid)
    obj=np.ascontiguousarray(X[valid]); pts=np.ascontiguousarray(q[valid])
    ok,r,t,ids=cv.solvePnPRansac(obj,pts,K,None,iterationsCount=160,reprojectionError=2.6,confidence=.997,flags=cv.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids)<24 or len(ids)<len(obj)*.40: return None
    ids=ids.flatten()
    r,t=cv.solvePnPRefineLM(obj[ids],pts[ids],K,None,r,t)
    R=cv.Rodrigues(r)[0]; t=t.ravel()
    cam=obj@R.T+t
    proj=cam@K.T
    err=np.linalg.norm(proj[:,:2]/np.maximum(proj[:,2:],1e-10)-pts,axis=1)
    keep=(cam[:,2]>0)&(err<2.7)
    if keep.sum()<24 or np.ptp(pts[keep],axis=0).min()<48: return None
    good=np.zeros(len(q),bool); good[vec[keep]]=True
    return R,t,good,float(np.median(err[keep]))

class VO:
    def __init__(self):
        self.ref=None; self.prev=None; self.R=np.eye(3); self.t=np.zeros(3)
        self.bootstrap=None; self.last_kf=None; self.keys=[]; self.all_keys=[]; self.next_id=0
    def setup(self,g,i):
        self.ref=(g,spread(g,[]),i)
    def update(self,g,i):
        empty=np.empty((0,3)); pix=np.empty((0,2))
        if self.prev is None:
            if self.ref is None: self.setup(g,i); return None,empty,pix,0
            old,p,oi=self.ref
            ok,q=lk(old,g,p); p,q=p[ok],q[ok]
            if len(q)<130:
                if i-oi>10: self.setup(g,i)
                return None,empty,pix,0
            if np.median(np.linalg.norm(p-q,axis=1))<7.: return None,empty,pix,0
            E,inl=cv.findEssentialMat(p,q,K,method=cv.RANSAC,prob=.999,threshold=1.1)
            if E is None or E.shape!=(3,3): return None,empty,pix,0
            n,R,t,m=cv.recoverPose(E,p,q,K,distanceThresh=200,mask=inl)[:4]
            t=t.ravel()
            X,keep=tri(p,q,np.eye(3),np.zeros(3),R,t,1.0)
            keep &= (m.ravel()>0)
            if n<85 or keep.sum()<85 or keep.sum()<.28*len(q):
                if i-oi>28: self.setup(g,i)
                return None,empty,pix,0
            X[~keep]=np.nan
            self.bootstrap=(oi,i); self.last_kf=i
            self.ref=None
            self.store(g,q,X,i,R,t,True)
            return (R,t,0.),X[keep],q[keep],int(keep.sum())
        sources=[self.prev]+[v for v in reversed(self.keys) if v[3]!=self.prev[3]][:3]
        for sg,sp,sX,si,sR,st in sources:
            ok,q=lk(sg,g,sp); q=q[ok]; p=sp[ok]; X=sX[ok].copy()
            res=pose(q,X)
            if res is not None: break
        else: return None,empty,pix,0
        R,t,good,err=res
        bad=np.isfinite(X[:,0])&~good
        p,q,X,good=p[~bad],q[~bad],X[~bad],good[~bad]
        fresh=empty; fpx=pix
        iskey=(i-self.last_kf>=5) and (i%25!=12)
        if iskey:
            # Propagate short tracks against a saved keyframe so the triangulation baseline is nonzero.
            for ag,ap,aX,ai,aR,at in reversed(self.keys[-3:]):
                if i-ai<4: continue
                back,aq=lk(g,ag,q)
                cand=(~np.isfinite(X[:,0]))&back
                if cand.sum()<12: continue
                ids=np.flatnonzero(cand)
                Y,sel=tri(aq[cand],q[cand],aR,at,R,t,.65)
                existing=X[good]
                if len(existing):
                    dep=(existing@R.T+t)[:,2]
                    yz=(Y@R.T+t)[:,2]
                    lo,hi=np.quantile(dep,[.05,.95])
                    sel&=(yz>lo*.35)&(yz<hi*2.3)
                X[ids[sel]]=Y[sel]
                fresh=Y[sel]; fpx=q[ids[sel]]
                if len(fresh)>25: break
            self.last_kf=i
        self.store(g,q,X,i,R,t,iskey)
        return (R,t,err),fresh,fpx,int(good.sum())
    def store(self,g,p,X,i,R,t,key):
        plus=spread(g,p)
        self.prev=(g,np.vstack([p,plus]).astype(np.float32),np.vstack([X,np.full((len(plus),3),np.nan)]),i,R,t)
        if key:
            self.keys=(self.keys+[self.prev])[-4:]
            self.all_keys.append(self.prev)

def build_db_one(kf,sift):
    g,p,X,i,R,t=kf
    inds=np.flatnonzero(np.isfinite(X[:,0]))
    if len(inds)<8: return np.empty((0,128),np.float32),np.empty((0,3),np.float32)
    detected,ds=sift.detectAndCompute(g,None)
    if ds is None: return np.empty((0,128),np.float32),np.empty((0,3),np.float32)
    xy=np.array([kp.pt for kp in detected],dtype=np.float32)
    dist,near=cKDTree(p[inds]).query(xy,k=1)
    keep=dist<3.0
    if not np.any(keep): return np.empty((0,128),np.float32),np.empty((0,3),np.float32)
    jj=inds[near[keep]]
    return ds[keep].astype(np.float32),X[jj].astype(np.float32)

class Relocalizer:
    """Build a SIFT-to-3D lookup off the frame thread and verify recovery with PnP."""
    def __init__(self):
        self.q=queue.Queue(maxsize=64); self.lock=threading.Lock(); self.db_desc=[]; self.db_xyz=[]
        self.keyframes=0; self.index_ms=[]; self.sift=cv.SIFT_create(nfeatures=1800,contrastThreshold=.012)
        self.query_sift=cv.SIFT_create(nfeatures=1800,contrastThreshold=.012); self.matcher=cv.BFMatcher(cv.NORM_L2)
        self.error=None; self.thread=threading.Thread(target=self._run,name='pose-map-index',daemon=True); self.thread.start()
    def submit(self,kf): self.q.put_nowait(kf)
    def _run(self):
        try:
            while True:
                kf=self.q.get()
                if kf is None: break
                ts=time.perf_counter(); d,x=build_db_one(kf,self.sift); elapsed=(time.perf_counter()-ts)*1000
                with self.lock:
                    self.index_ms.append(elapsed); self.keyframes+=1
                    if len(d): self.db_desc.append(d); self.db_xyz.append(x)
        except Exception as e: self.error=e
    def recover(self,g,top_k=5,query_features=None):
        t0=time.perf_counter()
        with self.lock:
            recent_desc=self.db_desc[-top_k:]; recent_xyz=self.db_xyz[-top_k:]; kfs=self.keyframes
            if len(recent_desc)<3: return None,dict(reason='not enough indexed keyframes',keyframes=kfs,elapsed_ms=(time.perf_counter()-t0)*1000)
            dbd=np.vstack(recent_desc); dbx=np.vstack(recent_xyz)
        if query_features is None:
            qkp,qdesc=self.query_sift.detectAndCompute(g,None); detect_ms=(time.perf_counter()-t0)*1000; self.last_query_features=(qkp,qdesc)
        else:
            qkp,qdesc=query_features; detect_ms=0.
        if qdesc is None or len(dbd)<2: return None,dict(reason='insufficient descriptors',detect_ms=detect_ms,db_n=len(dbd),elapsed_ms=(time.perf_counter()-t0)*1000)
        tm=time.perf_counter(); pairs=self.matcher.knnMatch(qdesc.astype(np.float32),dbd.astype(np.float32),k=2); match_ms=(time.perf_counter()-tm)*1000
        good=[m for m,n in pairs if m.distance<.82*n.distance and m.distance<480]
        good.sort(key=lambda m:m.distance); chosen=[]; seen_q=set(); seen_xyz=set()
        for m in good:
            if m.queryIdx in seen_q: continue
            xyz=dbx[m.trainIdx]; voxel=tuple(np.round(xyz,3))
            if voxel in seen_xyz: continue
            seen_q.add(m.queryIdx); seen_xyz.add(voxel); chosen.append(m)
        if len(chosen)<24: return None,dict(reason='too few descriptor matches',detect_ms=detect_ms,match_ms=match_ms,db_n=len(dbd),query_n=len(qkp),ratio_n=len(good),corr_n=len(chosen),elapsed_ms=(time.perf_counter()-t0)*1000)
        obj=np.ascontiguousarray([dbx[m.trainIdx] for m in chosen],dtype=np.float32)
        pts=np.ascontiguousarray([qkp[m.queryIdx].pt for m in chosen],dtype=np.float32)
        ok,r,t,ids=cv.solvePnPRansac(obj,pts,K,None,iterationsCount=1500,reprojectionError=3.0,confidence=.999,flags=cv.SOLVEPNP_EPNP)
        if not ok or ids is None: return None,dict(reason='PnP RANSAC failed',detect_ms=detect_ms,match_ms=match_ms,corr_n=len(chosen),elapsed_ms=(time.perf_counter()-t0)*1000)
        ids=ids.ravel()
        if len(ids)>=6: r,t=cv.solvePnPRefineLM(obj[ids],pts[ids],K,None,r,t)
        R=cv.Rodrigues(r)[0]; t=t.ravel(); cam=obj@R.T+t; proj=cam@K.T
        errs=np.linalg.norm(proj[:,:2]/np.maximum(cam[:,2,None],1e-8)-pts,axis=1); inl=(cam[:,2]>0)&(errs<2.7); ii=np.flatnonzero(inl)
        spread=np.ptp(pts[ii],axis=0) if len(ii) else np.array([0.,0.]); median=float(np.median(errs[ii])) if len(ii) else None
        accepted=len(ii)>=24 and len(ii)>=.40*len(chosen) and spread.min()>=48 and median is not None
        info=dict(ok=bool(accepted),reason='accepted' if accepted else 'failed geometric gates',db_n=len(dbd),keyframes=kfs,query_n=len(qkp),ratio_n=len(good),corr_n=len(chosen),inliers=int(len(ii)),spread_px=spread.tolist(),median_reproj_px=median,detect_ms=detect_ms,match_ms=match_ms,elapsed_ms=(time.perf_counter()-t0)*1000)
        return ((R,t,obj[ii],pts[ii]) if accepted else None),info
    def recover_adaptive(self,g):
        started=time.perf_counter(); tries=[]; query=None; got=None; info=None; detect_ms=0.
        for k in (5,10,20):
            got,info=self.recover(g,k,query)
            detect_ms=max(detect_ms,float(info.get('detect_ms',0.) or 0.))
            tries.append(dict(k=k,reason=info.get('reason'),corr_n=info.get('corr_n'),inliers=info.get('inliers')))
            if got: break
            query=getattr(self,'last_query_features',None)
        info['adaptive_tries']=tries; info['detect_ms']=detect_ms
        info['attempt_total_ms']=(time.perf_counter()-started)*1000
        return got,info
    def close(self):
        self.q.put(None); self.thread.join()
        if self.error: raise self.error

class GS:
    def __init__(self):
        import gs_helpers as q
        import torch
        self.torch=torch; self.q=q; self.r=q
        self.dev='cuda'; self.ext=30.
        self.eng=q.FastGpuQP2BregmanSh2Engine()
        self.blo=self.gpu([-1e30]*3+[-13.]*3+[-1e30]*3+[-11.]+[-2.5]*3)
        self.trust=self.gpu([.00024]*3+[.0085]*3+[.0075]*3+[.085]+[.030]*3)
        self.A=self.gpu(np.empty((0,13))); self.S=self.gpu(np.empty((0,24))); self.v=[]; self.vox=set()
        torch.cuda.synchronize()
    def gpu(self,x,dtype=None):
        t=self.torch
        return t.as_tensor(np.asarray(x),dtype=dtype or t.float32,device=self.dev).contiguous()
    def view(self,im,R,t):
        return self.gpu(R.reshape(9)), self.gpu(-R.T@t/self.ext), self.gpu(Kv), self.gpu(cv.cvtColor(im,cv.COLOR_BGR2RGB),self.torch.uint8)
    def ingest(self,im,R,t,X,pix):
        T=self.torch
        added=[]
        for xx,uv in zip(X,pix):
            key=tuple(np.floor(xx/.035).astype('int64'))
            if key not in self.vox:
                self.vox.add(key); added.append((xx,uv))
        if added:
            pts=np.array([a[0] for a in added]); uv=np.array([a[1] for a in added]).round().astype(int)
            if len(pts)>1:
                d=cKDTree(pts).query(pts,k=2)[0][:,1]
            else: d=np.array([.08])
            z=(pts@R.T+t)[:,2]
            size=np.clip(d*.60, z*1.4/K[0,0],z*4.5/K[0,0])
            dsize=np.log(np.maximum(size/self.ext,1e-6))
            pp=np.zeros((len(pts),13),np.float32)
            pp[:,:3]=pts/self.ext; pp[:,3:6]=dsize[:,None]; pp[:,9]=.49
            pp[:,10:13]=im[uv[:,1],uv[:,0],::-1]/255.
            self.A=T.cat([self.A,self.gpu(pp)]); self.S=T.cat([self.S,self.gpu(np.zeros((len(pts),24),np.float32))])
        self.v=(self.v+[self.view(im,R,t)])[-4:]
        return len(added)
    def optimize(self):
        if not self.v or not len(self.A): return False
        T=self.torch
        Rg,C,Ks,rgb=[T.stack(l) for l in zip(*self.v)]
        found=T.arange(len(self.A),device=self.dev)
        if len(found)>16000:
            found=T.topk(((self.A[:,:3]-C[-1])**2).sum(1),k=16000,largest=False).indices.sort()[0]
        vs=dict(R=Rg,C_norm=C,K=Ks,gt_rgb_u8=rgb,gt_alpha_u8=T.full(rgb.shape[:3],255,dtype=T.uint8,device=self.dev),W=W,H=H,area_scale=1.)
        ok=self.q.step_c_local_v5_optimization(self.eng,self.A,self.S,found,list(range(len(self.v))),vs,1,self.ext,.10,-1.5,self.trust,.018,.25,self.blo)
        T.cuda.synchronize()
        return bool(ok)
    def render(self,bgr,R,t):
        T=self.torch
        Rg,C,Ks,rgb=self.view(bgr,R,t)
        p,a=self.eng.render_views(self.A,self.S,Rg[None],C[None],Ks[None],W,H,bg_rgb=(0.,0.,0.),use_sh=True)
        p=p.clamp(0,1); gt=rgb[None].float()/255
        psnr=-10*math.log10(max(float(((p-gt)**2).mean()),1e-10))
        ssim=float(self.r._compute_ssim_gpu(p,gt,self.eng.kh,self.eng.kv))
        pred=p[0].mul(255).round().byte().cpu().numpy()[:,:,::-1]
        return psnr,ssim,pred
    def save(self,out):
        self.q.export_world_ply_sh2(self.A,self.S,np.zeros(3),self.ext,out/'camera_only_3dgs.ply')
        np.savez_compressed(out/'camera_only_gaussians.npz',points=self.A[:,:3].cpu().numpy()*self.ext,logit=self.A[:,9].cpu().numpy())

class AsyncMapper:
    """Keep VO on the frame loop; ingest accepted map points and optimize on a worker."""
    def __init__(self,gs,interval_s=2.0):
        self.gs=gs; self.interval_s=interval_s; self.q=queue.Queue(maxsize=64)
        self.items=[]; self.last_opt_s=None; self.latest_s=None; self.error=None
        self.thread=threading.Thread(target=self._run,name='3dgs-map-worker',daemon=True)
        self.thread.start()
    def submit(self,item):
        self.q.put_nowait(item)
    def _run(self):
        try:
            while True:
                item=self.q.get()
                if item is None: break
                im,R,t,X,pix,source_s,submitted=item
                added=self.gs.ingest(im,R,t,X,pix)
                self.latest_s=source_s
                optimize=False; optimize_ms=0.
                if self.last_opt_s is None or source_s-self.last_opt_s>=self.interval_s:
                    ts=time.perf_counter(); self.gs.optimize(); optimize_ms=(time.perf_counter()-ts)*1000
                    self.last_opt_s=source_s; optimize=True
                self.items.append(dict(source_s=source_s,added=added,optimize=optimize,optimize_ms=optimize_ms,
                    wait_ms=(time.perf_counter()-submitted)*1000,queue_depth=self.q.qsize()))
            if self.latest_s is not None and self.last_opt_s is not None and self.latest_s-self.last_opt_s>=self.interval_s:
                ts=time.perf_counter(); self.gs.optimize(); optimize_ms=(time.perf_counter()-ts)*1000
                self.items.append(dict(source_s=self.latest_s,added=0,optimize=True,optimize_ms=optimize_ms,wait_ms=0.,queue_depth=0))
        except Exception as e:
            self.error=e
    def close(self):
        self.q.put(None); self.thread.join()
        if self.error: raise self.error

def summary(vals):
    x=np.asarray(vals,float)
    return dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(x.max())) if len(x) else None

def main():
    global K, Kv
    p=argparse.ArgumentParser(description="RGB-only VO and 3DGS replay at 5 Hz; no LiDAR, IMU, or pose input.")
    p.add_argument('--data-dir', type=Path, required=True, help='Directory containing the 5 Hz video and undistorted calibration JSON.')
    p.add_argument('--out',type=Path,required=True); p.add_argument('--start',type=int,default=404); p.add_argument('--end',type=int,default=920)
    p.add_argument('--pace',action='store_true'); p.add_argument('--vo-only',action='store_true')
    a=p.parse_args()
    if a.start < 0 or a.end < a.start:
        p.error('Expected 0 <= --start <= --end.')
    meta = a.data_dir / 'undistort_video_meta.json'
    video = a.data_dir / 'QUARRY1_CAMERA_5FPS_UNDISTORT_B00.mp4'
    if not meta.is_file() or not video.is_file():
        p.error('--data-dir must contain undistort_video_meta.json and QUARRY1_CAMERA_5FPS_UNDISTORT_B00.mp4.')
    original_K = np.asarray(json.loads(meta.read_text(encoding='utf-8'))['K_new'], dtype=float)
    if original_K.shape != (3,3) or not np.isfinite(original_K).all() or min(original_K[0,0],original_K[1,1]) <= 0:
        p.error('K_new must be a finite 3x3 calibration matrix with positive focal lengths.')
    K=original_K*np.array([[.5],[.5],[1.]])
    Kv=K[0,0],K[1,1],K[0,2],K[1,2]
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened() or not cap.set(cv.CAP_PROP_POS_FRAMES,a.start) or int(cap.get(cv.CAP_PROP_POS_FRAMES))!=a.start:
        p.error(f'Could not read frame {a.start} from {video.name}.')
    if (int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))) != (1440,1080) or abs(cap.get(cv.CAP_PROP_FPS)-5)>0.02:
        p.error('Expected the Quarry1 undistorted 1440x1080, 5 FPS video.')
    a.out.mkdir(parents=True,exist_ok=True)
    vo=VO(); gs=None if a.vo_only else GS(); mapper=AsyncMapper(gs) if gs else None; relocalizer=Relocalizer()
    rows=[]; held=[]; traj=[]; dq=[]; last_reloc_attempt=-1000; relog=[]; t0=time.perf_counter()
    for i in range(a.start,a.end+1):
        rel=(i-a.start)/5; ready=t0+rel
        if a.pace: time.sleep(max(0,ready-time.perf_counter()))
        ts=time.perf_counter()
        yes,bgr=cap.read()
        if not yes: raise RuntimeError(f'decode stopped at {i}')
        im=cv.resize(bgr,(W,H),interpolation=cv.INTER_AREA)
        g=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        td=time.perf_counter()
        pose0,X,px,inl=vo.update(g,i)
        recovery_info=None; did_relocalize=False
        if pose0 is not None and vo.last_kf==i and vo.all_keys:
            relocalizer.submit(vo.all_keys[-1])
        if pose0 is None and i-last_reloc_attempt>=5 and relocalizer.keyframes>=3:
            last_reloc_attempt=i; recovered,recovery_info=relocalizer.recover_adaptive(g); relog.append(dict(index=i,**recovery_info))
            if recovered:
                Rr,tr,Xr,pxr=recovered; err=float(recovery_info['median_reproj_px'])
                vo.last_kf=i; vo.store(g,pxr,Xr,i,Rr,tr,True); relocalizer.submit(vo.all_keys[-1])
                pose0=(Rr,tr,err); X= Xr; px=pxr; inl=len(Xr); did_relocalize=True
        tv=time.perf_counter()
        seed=None; accepted=None; key=did_relocalize or (pose0 is not None and vo.last_kf==i and i%25!=12)
        if pose0 is not None:
            R,t,err=pose0
            traj.append((i,R,t))
            if i%25==12: held.append((i,im.copy(),R.copy(),t.copy()))
        if mapper and pose0 is not None and key:
            mapper.submit((im.copy(),R.copy(),t.copy(),X.copy(),px.copy(),rel,time.perf_counter()))
        te=time.perf_counter()
        rows.append(dict(index=i,pose=pose0 is not None,relocalized=did_relocalize,inliers=inl,err_px=(pose0[2] if pose0 is not None else None),key=key,added=seed,accepted=accepted,decode_ms=(td-ts)*1000,vo_ms=(tv-td)*1000,relocalize_ms=(recovery_info.get('attempt_total_ms',recovery_info.get('elapsed_ms',0.)) if recovery_info else 0.),service_ms=(te-ts)*1000,finish_latency_ms=(te-ready)*1000 if a.pace else None,queue_ms=max(0,(ts-ready)*1000) if a.pace else None,map_queue=mapper.q.qsize() if mapper else 0))
        if (i-a.start+1)%50==0 or i==a.end:
            print(f'{i-a.start+1}/{a.end-a.start+1} pose={len(traj)} boot={vo.bootstrap} mapq={mapper.q.qsize() if mapper else 0}',flush=True)
    stream_wall=time.perf_counter()-t0
    cap.release()
    if mapper: mapper.close()
    relocalizer.close()
    wall=time.perf_counter()-t0
    if traj:
        np.savez_compressed(a.out/'camera_only_poses.npz',idx=[v[0] for v in traj],R=[v[1] for v in traj],t=[v[2] for v in traj])
    Krows=[r for r in rows if r['key']]
    map_items=mapper.items if mapper else []
    st=dict(start=a.start,end=a.end,n=len(rows),paced=a.pace,wall_s=wall,stream_wall_s=stream_wall,map_drain_s=max(0.,wall-stream_wall),map_queue_max=max((r['map_queue'] for r in rows),default=0),map_points_ingested=sum(m['added'] for m in map_items),map_optimizations=sum(m['optimize'] for m in map_items),map_worker_wait_ms=summary([m['wait_ms'] for m in map_items]) if map_items else None,relocalized_frames=[r['index'] for r in rows if r.get('relocalized')],relocalizer_attempts=len(relog),relocalizer_results=relog,relocalizer_index_keyframes=relocalizer.keyframes,relocalizer_index_descriptors=sum(len(v) for v in relocalizer.db_desc),relocalizer_lookup_keyframes='adaptive_5_then_10_then_20',relocalizer_index_ms=summary(relocalizer.index_ms) if relocalizer.index_ms else None,async_map=True,bootstrap=vo.bootstrap,poses=len(traj),poses_after_boot=(len(rows)-vo.bootstrap[1]+a.start if vo.bootstrap else 0),map_updates=(sum(m['optimize'] for m in map_items) if gs else 0),accepted=sum(r['accepted'] is True for r in rows),effective_fps=len(rows)/wall,compute_capacity_fps=1000/np.mean([r['service_ms'] for r in rows]),pose_p95_px=float(np.quantile([r['err_px'] for r in rows if r['pose']],.95)) if traj else None,decode_ms=summary([r['decode_ms'] for r in rows]),vo_ms=summary([r['vo_ms'] for r in rows]),gs_update_ms=summary([m['optimize_ms'] for m in map_items if m['optimize']]) if gs else None,service_ms=summary([r['service_ms'] for r in rows]),queue_ms=summary([r['queue_ms'] for r in rows]) if a.pace else None,last_queue_ms=summary([r['queue_ms'] for r in rows[-100:]]) if a.pace else None,finish_latency_ms=summary([r['finish_latency_ms'] for r in rows]) if a.pace else None,wall_map_fps=(sum(m['optimize'] for m in map_items)/wall if gs else 0),splats=(len(gs.A) if gs else 0))
    (a.out/'metrics.json').write_text(json.dumps(dict(summary=st,frames=rows),indent=2))
    if gs and len(gs.A):
        gs.save(a.out)
        for i,im,R,t in held:
            ps,ss,pred=gs.render(im,R,t)
            dq.append(dict(index=i,psnr=ps,ssim=ss))
            if i in [v[0] for v in held[::max(1,len(held)//6)]]:
                cv.imwrite(str(a.out/f'view_{i:04d}.jpg'),np.concatenate([im,pred],axis=1),[cv.IMWRITE_JPEG_QUALITY,92])
        if dq: st['holdouts']=dict(n=len(dq),psnr=summary([d['psnr'] for d in dq]),ssim=summary([d['ssim'] for d in dq]))
        st['peak_vram_mib']=gs.torch.cuda.max_memory_allocated()/1048576
    (a.out/'metrics.json').write_text(json.dumps(dict(summary=st,frames=rows,holdout_views=dq),indent=2))
    print(json.dumps(st,indent=2),flush=True)
if __name__=='__main__': main()
