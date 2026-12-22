"""Shared, object-independent losses extracted from the original star experiment.

These functions accept arbitrary vertex/triangle counts; no object-specific indices.
"""
import numpy as np

def sample_field(fields,uv,width,coefficients=None):
    """Bilinear scalar-field values AND exact local spatial derivatives."""
    if coefficients is not None:
        from .fields import sample_cubic
        return sample_cubic(coefficients,uv,width)
    K,H,W=fields.shape
    xy=uv*width+np.array([W/2-.5,H/2-.5])
    # Outside the image is NOT zero loss. Extend the clamped distance field
    # by distance to the image rectangle, so off-screen geometry cannot escape.
    upper=np.array([W-1.000001,H-1.000001]);clamped=np.clip(xy,0,upper)
    x=clamped[...,0];y=clamped[...,1]
    ix=x.astype(int);iy=y.astype(int);fx=x-ix;fy=y-iy
    view=np.arange(K)[:,None]
    v00=fields[view,iy,ix];v10=fields[view,iy,ix+1]
    v01=fields[view,iy+1,ix];v11=fields[view,iy+1,ix+1]
    value=(1-fx)*(1-fy)*v00+fx*(1-fy)*v10+(1-fx)*fy*v01+fx*fy*v11
    derivative=np.stack([(1-fy)*(v10-v00)+fy*(v11-v01),
                         (1-fx)*(v01-v00)+fx*(v11-v10)],axis=-1)*width
    derivative*=((xy>=0)&(xy<=upper))
    offset=xy-clamped;extra=np.linalg.norm(offset,axis=-1)
    value+=extra/width
    derivative+=offset/np.maximum(extra[...,None],1e-15)
    return value,derivative


def reverse_silhouette_matches(tri,targets,pixel_tolerance=0.,chunk_size=128):
    """Exact 2D AABB-pruned nearest triangle-edge matches for uncovered mask pixels."""
    K,T,_,_=tri.shape;M=targets.shape[1]
    if K==0 or M==0 or T==0:
        empty_i=np.empty(0,int);empty_f=np.empty(0,float);empty_2=np.empty((0,2),float)
        return dict(vk=empty_i,vm=empty_i,fi=empty_i,ei=empty_i,t=empty_f,delta=empty_2,d=empty_f,M=M)
    tol=float(pixel_tolerance);tol2=tol*tol
    vk_list=[];vm_list=[];fi_list=[];ei_list=[];t_list=[];delta_list=[];d_list=[]
    for k in range(K):
        tri_k=tri[k];p_k=targets[k]
        A=tri_k[:,0];B=tri_k[:,1];C=tri_k[:,2]
        v0=B-A;v1=C-A
        den=v0[:,0]*v1[:,1]-v0[:,1]*v1[:,0]
        valid_tri=np.abs(den)>1e-14
        safe=np.where(valid_tri,den,1.)
        tri_min=tri_k.min(axis=1);tri_max=tri_k.max(axis=1)
        inside=np.zeros(M,bool)
        for start in range(0,M,chunk_size):
            end=min(M,start+chunk_size);pc=p_k[start:end]
            in_box=(
                (pc[:,0:1]>=tri_min[None,:,0]-1e-12)&(pc[:,0:1]<=tri_max[None,:,0]+1e-12)&
                (pc[:,1:2]>=tri_min[None,:,1]-1e-12)&(pc[:,1:2]<=tri_max[None,:,1]+1e-12)&
                valid_tri[None,:]
            )
            mc,tc=np.nonzero(in_box)
            if len(mc):
                v2=pc[mc]-A[tc]
                u=(v2[:,0]*v1[tc,1]-v2[:,1]*v1[tc,0])/safe[tc]
                v=(v0[tc,0]*v2[:,1]-v0[tc,1]*v2[:,0])/safe[tc]
                hit=(u>=0)&(v>=0)&(u+v<=1)
                if np.any(hit):inside[start+mc[hit]]=True
        out_idx=np.flatnonzero(~inside)
        if not len(out_idx):continue
        starts=tri_k;ends=np.roll(tri_k,-1,axis=1);edge=ends-starts
        edge_len2=np.maximum(np.sum(edge*edge,axis=-1),1e-15)
        k_seed=min(4,T)
        for start in range(0,len(out_idx),chunk_size):
            m_chunk=out_idx[start:min(len(out_idx),start+chunk_size)]
            po=p_k[m_chunk]
            dx=np.maximum(0.,np.maximum(tri_min[None,:,0]-po[:,0:1],po[:,0:1]-tri_max[None,:,0]))
            dy=np.maximum(0.,np.maximum(tri_min[None,:,1]-po[:,1:2],po[:,1:2]-tri_max[None,:,1]))
            box_d2=dx*dx+dy*dy
            if T>k_seed:seed_t=np.argpartition(box_d2,k_seed-1,axis=1)[:,:k_seed]
            else:seed_t=np.broadcast_to(np.arange(T),(len(po),T))
            rel_s=po[:,None,None,:]-starts[seed_t]
            t_s=np.clip(np.sum(rel_s*edge[seed_t],axis=-1)/edge_len2[seed_t],0.,1.)
            cl_s=starts[seed_t]+t_s[...,None]*edge[seed_t]
            d2_s=np.sum((cl_s-po[:,None,None,:])**2,axis=-1)
            ub2=d2_s.min(axis=(1,2))
            need_mask=ub2>tol2
            if not np.any(need_mask):continue
            need_pos=np.flatnonzero(need_mask)
            cand_mask=box_d2[need_mask]<=ub2[need_mask,None]+1e-15
            mc_loc,tc_cand=np.nonzero(cand_mask)
            po_need=po[need_mask]
            rel_c=po_need[mc_loc,None,:]-starts[tc_cand]
            t_c=np.clip(np.sum(rel_c*edge[tc_cand],axis=-1)/edge_len2[tc_cand],0.,1.)
            cl_c=starts[tc_cand]+t_c[...,None]*edge[tc_cand]
            delta_c=cl_c-po_need[mc_loc,None,:]
            d2_c=np.sum(delta_c*delta_c,axis=-1)
            ei_c=d2_c.argmin(axis=1)
            rows_c=np.arange(len(mc_loc))
            d2_tri=d2_c[rows_c,ei_c]
            order=np.lexsort((tc_cand,d2_tri,mc_loc))
            first=np.concatenate(([True],mc_loc[order[1:]]!=mc_loc[order[:-1]]))
            best=order[first]
            d_best=np.sqrt(d2_tri[best])
            act=d_best>tol
            if not np.any(act):continue
            sel=best[act]
            loc_win=mc_loc[sel]
            m_win=m_chunk[need_pos[loc_win]]
            fi_win=tc_cand[sel];ei_win=ei_c[sel]
            vk_list.append(np.full(len(sel),k,int))
            vm_list.append(m_win)
            fi_list.append(fi_win);ei_list.append(ei_win)
            t_list.append(t_c[sel,ei_win])
            delta_list.append(delta_c[sel,ei_win])
            d_list.append(d_best[act])
    if not vk_list:
        empty_i=np.empty(0,int);empty_f=np.empty(0,float);empty_2=np.empty((0,2),float)
        return dict(vk=empty_i,vm=empty_i,fi=empty_i,ei=empty_i,t=empty_f,delta=empty_2,d=empty_f,M=M)
    return dict(vk=np.concatenate(vk_list),vm=np.concatenate(vm_list),
                fi=np.concatenate(fi_list),ei=np.concatenate(ei_list),
                t=np.concatenate(t_list),delta=np.vstack(delta_list),
                d=np.concatenate(d_list),M=M)


def silhouette_terms(pred,a):
    """Analytic two-sided distance gradients wrt all projected mesh vertices."""
    K,P,_=pred.shape;faces=a['faces'];tri=pred[:,faces]
    bary=a['bary'];T=len(faces);S=len(bary)
    samples=np.einsum('sj,ktjd->ktsd',bary,tri).reshape(K,T*S,2)
    distance,field_gradient=sample_field(a['fields'],samples,a['width'],a.get('field_coefficients'))
    outside=np.maximum(distance-a['pixel_tolerance'],0)
    out_fw=a.get('out_face_weights')
    out_w=np.repeat(out_fw.reshape(K,T,1),S,axis=2).reshape(K,T*S) if out_fw is not None else 1.
    c_sil=a.get('silhouette_cauchy_pixels')
    use_cauchy_sil=(c_sil is not None and c_sil>0)
    if use_cauchy_sil:
        cn=float(c_sil)/a['width'];cn2=cn*cn
    if use_cauchy_sil and not a.get('non_cauchy_outside',False):
        r2_out=(outside**2)/cn2;w_out=1./(1.+r2_out)
        loss_out=float(np.mean(out_w*cn2*np.log1p(r2_out)))
        gs=(2*out_w*w_out*outside)[...,None]*field_gradient/(K*T*S)
    else:
        loss_out=float(np.mean(out_w*(outside**2)))
        gs=(2*out_w*outside)[...,None]*field_gradient/(K*T*S)
    gs=gs.reshape(K,T,S,2)
    grad=np.zeros_like(pred)
    act_k,act_t=np.nonzero(np.any(outside.reshape(K,T,S)>0,axis=2))
    if len(act_k):
        gt_act=np.einsum('tsd,sj->tjd',gs[act_k,act_t],bary)
        for corner in range(3):
            np.add.at(grad,(act_k,faces[act_t,corner]),gt_act[:,corner])
    # Reverse direction: each foreground pixel must be covered by the projected
    # triangle union. If not, its closest triangle edge supplies the derivative.
    rev=reverse_silhouette_matches(tri,a['targets'],a['pixel_tolerance'])
    M=rev['M'];loss_in=0.
    if len(rev['vk']):
        active=rev['d']-a['pixel_tolerance']
        tw=a.get('target_weights')
        w_rev=tw[rev['vk'],rev['vm']] if tw is not None else 1.
        if use_cauchy_sil:
            r2_in=(active**2)/cn2;w_in=1./(1.+r2_in)
            loss_in=float(np.sum(w_rev*cn2*np.log1p(r2_in))/(K*M))
            gd=(2*w_rev*w_in*active)[:,None]*rev['delta']/np.maximum(rev['d'][:,None],1e-15)/(K*M)
        else:
            loss_in=float(np.sum(w_rev*(active**2))/(K*M))
            gd=(2*w_rev*active)[:,None]*rev['delta']/np.maximum(rev['d'][:,None],1e-15)/(K*M)
        va=faces[rev['fi'],rev['ei']];vb=faces[rev['fi'],(rev['ei']+1)%3]
        t_sel=rev['t'][:,None]
        np.add.at(grad,(rev['vk'],va),gd*(1.-t_sel))
        np.add.at(grad,(rev['vk'],vb),gd*t_sel)
    return loss_out,loss_in,grad


def sample_rgb_images(rgb_images,k_idx,uv,width):
    """Bilinear multi-channel image values and exact derivatives wrt normalized uv."""
    K,H,W,C=rgb_images.shape
    xy=uv*width+np.array([W/2-.5,H/2-.5])
    upper=np.array([W-1.000001,H-1.000001])
    clamped=np.clip(xy,0.,upper)
    x=clamped[...,0];y=clamped[...,1]
    ix=x.astype(int);iy=y.astype(int)
    fx=(x-ix)[:,None];fy=(y-iy)[:,None]
    v00=rgb_images[k_idx,iy,ix]
    v10=rgb_images[k_idx,iy,ix+1]
    v01=rgb_images[k_idx,iy+1,ix]
    v11=rgb_images[k_idx,iy+1,ix+1]
    val=(1.-fx)*(1.-fy)*v00+fx*(1.-fy)*v10+(1.-fx)*fy*v01+fx*fy*v11
    d_dx=((1.-fy)*(v10-v00)+fy*(v11-v01))*width
    d_dy=((1.-fx)*(v01-v00)+fx*(v11-v10))*width
    in_b=((xy[:,0]>=0)&(xy[:,0]<=upper[0])&(xy[:,1]>=0)&(xy[:,1]<=upper[1]))[:,None]
    jac=np.stack([d_dx*in_b,d_dy*in_b],axis=-1)
    return val,jac


def photometric_terms(pred,a):
    """Dense 1-1 multi-view photometric consistency wrt projected mesh vertices."""
    obs_k=a.get('photo_obs_k')
    if obs_k is None or len(obs_k)==0 or not a.get('photo_weight',0.):
        return 0.,np.zeros_like(pred),dict(photo_rms=0.,photo_observations=0)
    obs_f=a['photo_obs_f'];obs_b=a['photo_obs_b'];target_rgb=a['photo_target_rgb']
    obs_w=a.get('photo_obs_w')
    tri_uv=pred[obs_k[:,None],a['faces'][obs_f]]
    uv=np.einsum('ni,nid->nd',obs_b,tri_uv)
    sampled,jac=sample_rgb_images(a['photo_images'],obs_k,uv,a['width'])
    res=sampled-target_rgb
    r2=np.sum(res*res,axis=1)
    c=float(a.get('photo_cauchy',.12));c2=c*c
    w_irl=1./(1.+r2/c2)
    w_eff=w_irl if obs_w is None else w_irl*obs_w
    pw=float(a['photo_weight']);N=float(len(obs_k))
    raw_terms=0.5*c2*np.log1p(r2/c2)
    if obs_w is not None:raw_terms*=obs_w
    loss=float(pw*np.mean(raw_terms))
    g_uv=(pw/N)*w_eff[:,None]*np.einsum('nci,nc->ni',jac,res)
    grad=np.zeros_like(pred)
    for corner in range(3):
        np.add.at(grad,(obs_k,a['faces'][obs_f,corner]),g_uv*obs_b[:,corner:corner+1])
    return loss,grad,dict(photo_rms=float(np.sqrt(np.mean(r2))),photo_observations=len(obs_k))


def _visibility_chunk(q,a):
    ci,pi=a['ci'],a['pi'];F=a['faces']
    tri=q[ci][:,F]
    D=q[ci,pi];e1=tri[:,:,1]-tri[:,:,0];e2=tri[:,:,2]-tri[:,:,0]
    h=np.cross(D[:,None],e2);det=np.sum(e1*h,axis=-1)
    valid=np.abs(det)>1e-12;inv=np.zeros_like(det);inv[valid]=1/det[valid]
    S=-tri[:,:,0];u=inv*np.sum(S*h,axis=-1);cross=np.cross(S,e1)
    v=inv*np.sum(D[:,None]*cross,axis=-1);t=inv*np.sum(e2*cross,axis=-1)
    incident=(F[None]==pi[:,None,None]).any(axis=-1)
    rho=a.get('penalty',0.)
    ok=valid&~incident&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>1e-7)
    if not rho:ok&=(t<1)
    candidates=np.where(ok,t,np.inf);face=candidates.argmin(axis=1)
    rows=np.arange(len(ci));near=candidates[rows,face]
    relative=a.get('relative_tolerance')
    tolerance=(np.full(len(D),relative) if relative is not None else
               .002*a['height']/np.maximum(D[:,2],.01))
    constraint=1-near-tolerance;residual=np.maximum(constraint,0)
    total_rays=float(a.get('_total_rays',len(ci)))
    base=a.get('base_weight',1.)
    rw=a.get('ray_weights')
    if rw is not None:
        w_ray=np.asarray(rw,float)
        loss=float(base*np.sum(w_ray*(residual**2))/total_rays);derivative=2*base*w_ray*residual
        if rho:
            dual=np.asarray(a.get('dual',np.zeros(len(ci))))
            active_dual=np.maximum(dual+rho*constraint,0)
            loss+=float(np.sum(w_ray*(active_dual**2-dual**2)/(2*rho))/total_rays)
            derivative+=w_ray*active_dual
        active_mask=(residual>a.get('feasibility_tolerance',0.))&(w_ray>0.)
    else:
        loss=float(base*np.sum(residual**2)/total_rays);derivative=2*base*residual
        if rho:
            dual=np.asarray(a.get('dual',np.zeros(len(ci))))
            active_dual=np.maximum(dual+rho*constraint,0)
            loss+=float(np.sum((active_dual**2-dual**2)/(2*rho))/total_rays)
            derivative+=active_dual
        active_mask=residual>a.get('feasibility_tolerance',0.)
    grad=np.zeros_like(q);active=np.flatnonzero(derivative>0)
    if len(active):
        f=face[active];views=ci[active];points=pi[active]
        normal=np.cross(e1[active,f],e2[active,f])
        denom=np.sum(normal*D[active],axis=-1)
        normal=normal/denom[:,None]
        factor=derivative[active]/total_rays
        np.add.at(grad,(views,points),factor[:,None]*near[active,None]*normal)
        alpha=np.column_stack([1-u[active,f]-v[active,f],u[active,f],v[active,f]])
        for corner in range(3):
            np.add.at(grad,(views,F[f,corner]),-factor[:,None]*alpha[:,corner,None]*normal)
        # Tolerance depends on D_z. Include its derivative for exact gradients.
        if relative is None:
            np.add.at(grad,(views,points,2),factor*.002*a['height']/np.maximum(D[active,2],.01)**2)
    return loss,grad,int(np.sum(active_mask)),constraint


def visibility_term(q,a):
    """An observed vertex must be the FIRST surface point on its own ray.

    Segment q_point*t intersects a nonincident triangle at t<1 -> occlusion.
    Differentiate the selected intersection implicitly, using its barycentrics.
    Intrinsics do not affect physical visibility; this term has no f gradient.
    """
    ci,pi=a['ci'],a['pi'];F=a['faces']
    if len(ci)==0:
        result=(0.,np.zeros_like(q),0)
        return (*result,np.empty(0)) if a.get('return_constraints') else result
    if len(ci)*len(F)<=250000:
        loss,grad,violations,constraint=_visibility_chunk(q,a)
        result=(loss,grad,violations)
        return (*result,constraint) if a.get('return_constraints') else result
    chunk=max(64,250000//max(len(F),1))
    total_loss=0.;total_grad=np.zeros_like(q);total_violations=0
    constraints=[] if a.get('return_constraints') else None
    dual_full=np.asarray(a['dual']) if a.get('dual') is not None else None
    rw_full=np.asarray(a['ray_weights'],float) if a.get('ray_weights') is not None else None
    for start in range(0,len(ci),chunk):
        end=min(len(ci),start+chunk)
        sub=dict(a,ci=ci[start:end],pi=pi[start:end],_total_rays=len(ci))
        if dual_full is not None:sub['dual']=dual_full[start:end]
        if rw_full is not None:sub['ray_weights']=rw_full[start:end]
        l,g,v,c=_visibility_chunk(q,sub)
        total_loss+=l;total_grad+=g;total_violations+=v
        if constraints is not None:constraints.append(c)
    result=(total_loss,total_grad,total_violations)
    return (*result,np.concatenate(constraints)) if constraints is not None else result

