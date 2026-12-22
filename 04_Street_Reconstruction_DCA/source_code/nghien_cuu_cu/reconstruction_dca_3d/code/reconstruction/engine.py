"""Category-independent mesh/camera objective using the original shared kernels."""
import copy
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from .losses import silhouette_terms,visibility_term,photometric_terms
from .mesh import laplacian,adjacent_folds,ray_anchors
from .priors import regularization,candidates
from .rotations import exp_rotation
from .point_terms import reprojection_term,cauchy_irls_weights


def _build_feature_tracks(pairs):
    """Merge pairwise matches across arbitrary views into conflict-free multi-view tracks."""
    parent={};comp_views={};comp_order={};raw_xy={}
    def find(node):
        while parent[node]!=node:
            parent[node]=parent[parent[node]]
            node=parent[node]
        return node
    def ensure(view,xy):
        key=(view,round(float(xy[0]),2),round(float(xy[1]),2))
        if key not in parent:
            parent[key]=key;comp_views[key]={view};comp_order[key]=len(comp_order);raw_xy[key]=np.asarray(xy,float)
        return key
    for pair in pairs:
        va=int(pair.get('view_a',0));vb=int(pair['view_b'])
        if va==vb:continue
        for a,b in zip(pair['pixels_a'],pair['pixels_b']):
            ka=ensure(va,a);kb=ensure(vb,b)
            ra,rb=find(ka),find(kb)
            if ra!=rb and comp_views[ra].isdisjoint(comp_views[rb]):
                if comp_order[rb]<comp_order[ra]:ra,rb=rb,ra
                parent[rb]=ra;comp_views[ra]|=comp_views[rb]
    groups={}
    for key in raw_xy:
        root=find(key)
        groups.setdefault(root,[]).append((key[0],raw_xy[key]))
    tracks=[]
    for obs in groups.values():
        if len(obs)<2:continue
        obs.sort(key=lambda item:item[0])
        tracks.append(obs)
    observations=[];anchors=[]
    for tid,obs in enumerate(tracks):
        anchors.append(obs[0])
        for view,xy in obs:
            observations.append((view,tid,xy))
    return observations,anchors


def arrays(images,masks,pairs,s,faces,mask_boundary_samples=None,mask_interior_samples=None):
    K,size=images.shape[:2];rng=np.random.default_rng(592);fields=[];targets=[]
    n_bound=int(mask_boundary_samples) if mask_boundary_samples is not None else max(96,int(round(320*size/512)))
    n_int=int(mask_interior_samples) if mask_interior_samples is not None else max(24,int(round(80*size/512)))
    for mask in masks:
        fields.append(distance_transform_edt(~mask).astype(np.float32)/size)
        picks=[]
        for region,n in ((mask&~binary_erosion(mask),n_bound),(mask,n_int)):
            yy,xx=np.nonzero(region);take=rng.choice(len(xx),n,replace=len(xx)<n)
            picks.append(np.column_stack([xx[take]+.5,yy[take]+.5]))
        targets.append((np.vstack(picks)-size/2)/size)
    observations,anchors=_build_feature_tracks(pairs)
    n_tracks=len(anchors)
    anchor_face=np.empty(n_tracks,int);bary=np.empty((n_tracks,3),float)
    by_view={}
    for tid,(v_ref,xy_ref) in enumerate(anchors):
        by_view.setdefault(v_ref,[]).append((tid,xy_ref))
    for v_ref,items in by_view.items():
        tids=np.array([t for t,_ in items],int)
        pix=np.array([xy for _,xy in items],float).reshape(-1,2)/size-.5
        af,ab=ray_anchors(s['X'],faces,s['C'][v_ref],s['g'][v_ref],np.exp(s['lf'][v_ref]),s['pp'][v_ref],pix)
        anchor_face[tids]=af;bary[tids]=ab
    return dict(k=K,width=size,height=1.,faces=faces,fields=np.array(fields),targets=np.array(targets),
                masks=masks,pixel_tolerance=1/size,bary=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[0,.5,.5],[.5,0,.5],[1/3]*3]),
                ci=np.array([o[0] for o in observations],int),pi=np.array([o[1] for o in observations],int),
                uv=np.array([o[2] for o in observations],float).reshape(-1,2)/size-.5,
                anchor_vertices=faces[anchor_face],anchor_bary=bary,
                L=laplacian(len(s['X']),faces),folds=adjacent_folds(faces),
                smooth_weight=1e-4,prior_weight=1e-3,compactness_weight=1/size**2,
                symmetry_candidates=candidates(),
                gauge_camera_distance=float(np.linalg.norm(s['C'][0])),
                initial_pp=s['pp'].copy(),initial_lf=s['lf'].copy(),
                initial_C=s['C'].copy(),initial_g=s['g'].copy(),
                calibration_weight=1/size**2,principal_sigma=.25,log_focal_sigma=np.log(2.))


def queries(s,a):
    if len(a['anchor_vertices'])==0:return np.empty((0,3))
    return np.einsum('tj,tjd->td',a['anchor_bary'],s['X'][a['anchor_vertices']])


def refresh_ray_anchors(s,a,cauchy_scale_px=None):
    """Re-anchor feature tracks onto current surface s['X'] and compute detached visibility ray weights."""
    b=dict(a)
    ci,pi,uv=b.get('ci'),b.get('pi'),b.get('uv')
    if ci is None or len(ci)==0 or len(b.get('anchor_vertices',[]))==0:
        b['vis_ray_weights']=np.empty(0,float)
        return b
    res_old=point_residuals(s,b)
    err_old_px=np.linalg.norm(res_old,axis=1)*b['width']
    faces=b['faces']
    n_tracks=len(b['anchor_vertices'])
    anchor_verts=b['anchor_vertices'].copy()
    anchor_bary=b['anchor_bary'].copy()
    by_view={}
    for tid in range(n_tracks):
        obs_idx=np.flatnonzero(pi==tid)
        if len(obs_idx)==0:continue
        m_best=obs_idx[int(np.argmin(err_old_px[obs_idx]))]
        by_view.setdefault(int(ci[m_best]),[]).append((tid,uv[m_best]))
    for v_ref,items in by_view.items():
        tids=np.array([t for t,_ in items],int)
        pix=np.array([xy for _,xy in items],float).reshape(-1,2)
        af,ab=ray_anchors(s['X'],faces,s['C'][v_ref],s['g'][v_ref],np.exp(s['lf'][v_ref]),s['pp'][v_ref],pix)
        anchor_verts[tids]=faces[af]
        anchor_bary[tids]=ab
    b['anchor_vertices']=anchor_verts
    b['anchor_bary']=anchor_bary
    res_new=point_residuals(s,b)
    c_px=float(cauchy_scale_px) if cauchy_scale_px is not None else float(b.get('cauchy_scale_pixels') or 3.0)
    w_cauchy=cauchy_irls_weights(res_new,b['width'],c_px,b.get('point_tolerance_pixels',0.))
    xt=queries(s,b)
    tri_a=s['X'][anchor_verts]
    fn=np.cross(tri_a[:,1]-tri_a[:,0],tri_a[:,2]-tri_a[:,0])
    fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-12)
    vd=s['C'][ci]-xt[pi]
    vd/=np.maximum(np.linalg.norm(vd,axis=1,keepdims=True),1e-12)
    cos_inc=np.abs(np.sum(fn[pi]*vd,axis=1))
    w_inc=np.clip((cos_inc-0.05)/0.12,0.,1.)
    b['vis_ray_weights']=np.where(w_cauchy<0.05,0.,w_cauchy*w_inc)
    return b


def objective(s,a,gauge=None):
    X=s['X'];K=len(s['C']);P=len(X);q=np.einsum('kij,kpj->kpi',s['g'],X[None]-s['C'][:,None])
    if np.any(q[...,2]<=.02):raise ValueError('Mesh crosses a camera plane.')
    f=np.exp(s['lf']);uv=f[:,None,None]*q[...,:2]/q[...,2,None]
    projected=uv+s['pp'][:,None]
    out,inside,gp=silhouette_terms(projected,a)
    photo_cost,photo_gp,photo_stats=photometric_terms(projected,a)
    if photo_stats['photo_observations']:gp=gp+photo_gp
    gq=np.zeros_like(q);gf=np.sum(gp*uv,axis=(1,2));gpp=gp.sum(axis=1)
    gq[...,:2]=gp*f[:,None,None]/q[...,2,None]
    gq[...,2]=-np.sum(gp*uv,axis=-1)/q[...,2]
    ci,pi=a['ci'],a['pi'];T=len(a['anchor_vertices']);point=0.;point_rmse=0.;violations=0;vis=0.;viscost=0.;max_violation=0.
    point_stats=dict(observations=0,outside_tolerance=0,max_px=0.)
    if len(ci):
        xt=queries(s,a);qt=np.einsum('kij,ktj->kti',s['g'],xt[None]-s['C'][:,None])
        pred=f[ci,None]*qt[ci,pi,:2]/qt[ci,pi,2,None]+s['pp'][ci]
        point,dr,point_stats=reprojection_term(
            pred-a['uv'],a['width'],a.get('point_tolerance_pixels',0.),
            cauchy_scale_pixels=a.get('cauchy_scale_pixels'),point_weights=a.get('point_weights'))
        point_rmse=point_stats['rms_px'];dr*=1.5
        dqt=np.zeros_like(qt);depth=qt[ci,pi,2]
        du=dr*f[ci,None]/depth[:,None]
        dz=-np.sum(dr*(pred-s['pp'][ci]),axis=1)/depth
        np.add.at(dqt,(ci,pi,slice(0,2)),du)
        np.add.at(dqt,(ci,pi,2),dz)
        np.add.at(gf,ci,np.sum(dr*(pred-s['pp'][ci]),axis=1));np.add.at(gpp,ci,dr)
        # Reuse the exact original first-hit kernel with query points appended
        # as arbitrary indices, then chain their gradients to mesh barycentrics.
        # Unknown metric scale: tolerance must be invariant to the similarity
        # gauge, instead of the old fixed absolute-depth tolerance.
        rw=a.get('vis_ray_weights')
        va=dict(ci=ci,pi=P+pi,faces=a['faces'],relative_tolerance=.001,base_weight=2.,return_constraints=True,
                penalty=a.get('visibility_penalty',0.),dual=a.get('visibility_dual',np.zeros(len(ci))),
                feasibility_tolerance=a.get('visibility_feasibility_tolerance',0.))
        if rw is not None:va['ray_weights']=rw
        viscost,dall,violations,constraints=visibility_term(np.concatenate([q,qt],axis=1),va)
        positive=np.maximum(constraints,0)
        if rw is not None:
            w_r=np.asarray(rw,float)
            vis=float(np.mean(w_r*(positive**2)))
            max_violation=float(np.max(positive*(w_r>0.))) if np.any(w_r>0.) else 0.
        else:
            vis=float(np.mean(positive**2));max_violation=float(np.max(positive))
        gq+=dall[:,:P];dqt+=dall[:,P:]
        for v in range(K):
            for j in range(3):
                np.add.at(gq[v],a['anchor_vertices'][:,j],dqt[v]*a['anchor_bary'][:,j,None])
    gx=np.einsum('kij,kpi->kpj',s['g'],gq).sum(0)
    gc=-np.einsum('kij,ki->kj',s['g'],gq.sum(1));gg=np.cross(q,gq).sum(1);gg[0]=0
    prior,pr,gh,parts=regularization(s,a);gx+=pr
    # Weak image-independent calibration priors select among underdetermined
    # crop/focal configurations; these values are NOT known camera parameters.
    # Explicit weak camera-selection prior, in the SAME image-noise units as
    # compactness: 1 equivalent pixel by default. The target is the generic
    # initialization assumption, not a moving estimate from the last stage.
    # It does not assert these cropped photographs really have centered K.
    reference_lf=a['initial_lf'] if a.get('anchor_to_initial_intrinsics') else np.full(K,np.log(2.))
    reference_pp=a['initial_pp'] if a.get('anchor_to_initial_intrinsics') else 0.
    cw=a.get('calibration_weight',1/a['width']**2)
    pw=cw/a.get('principal_sigma',.25)**2
    fw=cw/a.get('log_focal_sigma',np.log(2.))**2
    pp_pen=pw*np.mean((s['pp']-reference_pp)**2);lf_pen=fw*np.mean((s['lf']-reference_lf)**2)
    gpp+=2*pw*(s['pp']-reference_pp)/s['pp'].size;gf+=2*fw*(s['lf']-reference_lf)/len(f)
    sf_w=float(a.get('shared_focal_weight',0.));sf_pen=0.
    if sf_w>0. and K>1:
        dlf_shared=s['lf']-np.mean(s['lf'])
        sf_pen=float(sf_w*np.mean(dlf_shared**2))
        gf+=2.0*sf_w*dlf_shared/K
    pose_w=float(a.get('pose_anchor_weight',0.));pose_cost=0.
    if pose_w>0. and a.get('initial_C') is not None and a.get('initial_g') is not None:
        raw_rot=a.get('pose_rot_weight');raw_ctr=a.get('pose_center_weight')
        rot_w=pose_w if raw_rot is None else float(raw_rot)
        ctr_w=pose_w if raw_ctr is None else float(raw_ctr)
        init_C=np.asarray(a['initial_C'],float)
        g_dist=a.get('gauge_camera_distance')
        if g_dist is not None:
            d0=float(np.linalg.norm(init_C[0]))
            if d0>1e-8 and abs(d0-float(g_dist))>1e-12*float(g_dist):
                init_C=init_C*(float(g_dist)/d0)
        if ctr_w>0.:
            dC=s['C']-init_C
            pose_cost+=float(ctr_w*np.mean(np.sum(dC*dC,axis=1)))
            gc+=(2.0*ctr_w/K)*dC
        if rot_w>0. and K>1:
            init_g=np.asarray(a['initial_g'],float)
            dg=s['g'][1:]-init_g[1:]
            pose_cost+=float(0.5*rot_w*np.sum(dg*dg)/K)
            M=np.einsum('kij,klj->kil',s['g'][1:],init_g[1:])
            gg[1:]+=(rot_w/K)*np.stack([M[:,2,1]-M[:,1,2],M[:,0,2]-M[:,2,0],M[:,1,0]-M[:,0,1]],axis=1)
    contact_cost=0.;contact_stats={}
    if a.get('contact_model') is not None:
        raw,contact_gradient,contact_stats=a['contact_model'].term(X)
        weight=a.get('contact_weight',1/a['width']**2);contact_cost=weight*raw;gx+=weight*contact_gradient
    total=out+inside+photo_cost+1.5*point+viscost+prior+pp_pen+lf_pen+sf_pen+pose_cost+contact_cost
    stats=dict(total=total,point_rmse_px=point_rmse,model_to_image_px=np.sqrt(out)*a['width'],
               image_to_model_px=np.sqrt(inside)*a['width'],visibility_violations=violations,
               visibility_loss=vis,visibility_max_residual=max_violation,**parts)
    stats['data_cost']=out+inside+photo_cost+1.5*point+2*vis
    stats['image_cost']=out+inside+photo_cost+1.5*point
    stats['photo_cost']=photo_cost
    stats.update(photo_stats)
    stats['prior_cost']=prior
    stats['intrinsic_cost']=pp_pen+lf_pen+sf_pen+pose_cost
    stats['pose_anchor_cost']=pose_cost
    stats.update(contact_cost=contact_cost,**contact_stats)
    stats.update(point_max_error_px=point_stats['max_px'],point_observations=point_stats['observations'],
                 point_outside_tolerance=point_stats['outside_tolerance'],point_cost=1.5*point)
    for k in ('cauchy_weight_min','cauchy_weight_median','cauchy_effective_inliers'):
        if k in point_stats:stats[k]=point_stats[k]
    return total,dict(X=gx,C=gc,g=gg,lf=gf,pp=gpp,h=gh),stats


def point_residuals(s,a):
    ci,pi=a['ci'],a['pi']
    if not len(ci):return np.empty((0,2))
    xt=queries(s,a);qt=np.einsum('kij,ktj->kti',s['g'],xt[None]-s['C'][:,None])
    f=np.exp(s['lf']);pred=f[ci,None]*qt[ci,pi,:2]/qt[ci,pi,2,None]+s['pp'][ci]
    return pred-a['uv']


def irls_weights(s,a,cauchy_scale_pixels):
    return cauchy_irls_weights(point_residuals(s,a),a['width'],cauchy_scale_pixels,a.get('point_tolerance_pixels',0.))


def first_hit_constraints(s,a):
    q=np.einsum('kij,kpj->kpi',s['g'],s['X'][None]-s['C'][:,None]);xt=queries(s,a)
    qt=np.einsum('kij,ktj->kti',s['g'],xt[None]-s['C'][:,None])
    va=dict(ci=a['ci'],pi=len(s['X'])+a['pi'],faces=a['faces'],relative_tolerance=.001,
            penalty=1.,dual=np.zeros(len(a['ci'])),return_constraints=True)
    return visibility_term(np.concatenate([q,qt],axis=1),va)[-1]


def step(s,delta,a,gauge=None):
    t={key:value.copy() for key,value in s.items()}
    for key,d in delta.items():
        if key in ('g','h'):t[key]=exp_rotation(d)@s[key]
        else:t[key]+=d
    t['g'][0]=s['g'][0]
    # Pure similarity gauge: translates/scales BOTH geometry and cameras. It
    # cannot change projections and supplies no metric/object-size information.
    centre=t['X'].mean(0);t['X']-=centre;t['C']-=centre
    scale=a['gauge_camera_distance']/max(np.linalg.norm(t['C'][0]),1e-8)
    t['X']*=scale;t['C']*=scale
    t['lf']=np.clip(t['lf'],np.log(.4),np.log(12.));t['pp']=np.clip(t['pp'],-.8,.8)
    return t


def valid(s,a):
    q=np.einsum('kij,kpj->kpi',s['g'],s['X'][None]-s['C'][:,None])
    if not (np.isfinite(q).all() and np.all(q[...,2]>.02)):return False
    if a.get('compactness_weight',0.) or a.get('require_positive_volume',False):
        X=s['X'];tri=X[a['faces']];V=np.sum(tri[:,0]*np.cross(tri[:,1],tri[:,2]))/6
        radius=np.sqrt(np.mean(np.sum((X-X.mean(0))**2,axis=1)))
        if V<=1e-8*radius**3:return False
    if a.get('axis_constraint') is not None:
        from .axis_geometry import moments
        try:_,cov,_=moments(s['X'],a['faces'])
        except ValueError:return False
        if np.linalg.eigvalsh(cov)[0]<=1e-10*np.trace(cov):return False
    if a.get('reject_transverse_intersections',False):
        from .intersections import transverse_intersections
        tri=s['X'][a['faces']];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        scale=np.mean(np.sum((s['X']-s['X'].mean(0))**2,axis=1))
        if np.min(area)<=1e-10*scale:return False
        if a.get('contact_model') is None and transverse_intersections(s['X'],a['faces'],stop_after=1):return False
    if a.get('contact_model') is not None and a['contact_model'].audit(s['X'],first_only=True)['found']:return False
    return True
