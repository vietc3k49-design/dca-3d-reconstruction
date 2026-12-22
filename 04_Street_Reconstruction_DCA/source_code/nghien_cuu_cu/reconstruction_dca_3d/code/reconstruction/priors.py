"""Scale-invariant priors for arbitrary vertex/triangle counts; no class labels."""
import numpy as np
from scipy.spatial import cKDTree


def compactness(X,faces):
    """Log isoperimetric quotient: scale/rotation invariant, no target category.

    A^3/(36*pi*V^2) is 1 for a sphere, grows for elongation AND flattening.
    This is a preference for compact completion, not information from images.
    Requires an outward, closed mesh with positive signed volume.
    """
    tri=X[faces];e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
    cross=np.cross(e1,e2);length=np.maximum(np.linalg.norm(cross,axis=1),1e-15)
    A=.5*length.sum();V=np.sum(tri[:,0]*np.cross(tri[:,1],tri[:,2]))/6
    if V<=0 or A<=0:raise ValueError('Compactness needs positive area and signed volume.')
    normal=cross/length[:,None]
    db=.5*np.cross(e2,normal);dc=.5*np.cross(normal,e1)
    ga=np.zeros_like(X);gv=np.zeros_like(X)
    for j,da in enumerate((-db-dc,db,dc)):np.add.at(ga,faces[:,j],da)
    for j in range(3):
        np.add.at(gv,faces[:,j],np.cross(tri[:,(j+1)%3],tri[:,(j+2)%3])/6)
    raw=float(3*np.log(A)-2*np.log(V)-np.log(36*np.pi))
    return raw,3*ga/A-2*gv/V,dict(surface_area=A,signed_volume=V,isoperimetric_quotient=float(np.exp(raw)))


def symmetry(X,H,Q0,tree=None):
    centre=X.mean(0);Y0=X-centre;Q=H@Q0@H.T;Y=Y0@Q.T+centre
    N=len(X)
    if N<=256:
        delta=X[:,None]-Y[None];d2=np.sum(delta**2,axis=-1)
        ia=np.arange(N);ja=d2.argmin(axis=1);jb=np.arange(N);ib=d2.argmin(axis=0)
        da2=d2[ia,ja];db2=d2[ib,jb]
        diff_a=delta[ia,ja];diff_b=delta[ib,jb]
    else:
        if tree is None:tree=cKDTree(Y0)
        ia=np.arange(N);jb=np.arange(N)
        da,ja=tree.query(Y0@Q);db,ib=tree.query(Y0@Q.T)
        da2=da*da;db2=db*db
        diff_a=X-Y[ja];diff_b=X[ib]-Y
    gx=np.zeros_like(X);gy=np.zeros_like(X)
    for ii,jj,diff in [(ia,ja,diff_a),(ib,jb,diff_b)]:
        dr=diff/N
        np.add.at(gx,ii,dr);np.add.at(gy,jj,-dr)
    raw=float((da2.mean()+db2.mean())/2)
    grad=gx+gy@Q+np.sum(gy@(np.eye(3)-Q),axis=0)/N
    # Left tangent perturbation of the candidate symmetry frame H.
    gh=np.sum(np.cross(Y0@Q.T,gy)-np.cross(Y0,gy@Q),axis=0)
    scale=float(np.mean(np.sum(Y0**2,axis=1)))+1e-12
    grad=grad/scale-raw/(scale**2)*2*Y0/N
    return raw/scale,grad,gh/scale


def regularization(s,a):
    X=s['X'];N=len(X);Y=X-X.mean(0);scale=float(np.mean(np.sum(Y**2,axis=1)))+1e-12
    L=a['L'];r=L@X
    vw=a.get('vertex_smooth_weights')
    r2=np.sum(r*r,axis=1)
    if vw is not None:
        w_v=np.asarray(vw,float);w_v2=w_v*w_v
        raw=float(np.mean(w_v2*r2))
        smooth=raw/scale;gx=a['smooth_weight']*(2*L.T@(w_v2[:,None]*r)/(N*scale)-2*raw*Y/(N*scale**2))
    else:
        raw=float(np.mean(r2))
        smooth=raw/scale;gx=a['smooth_weight']*(2*L.T@r/(N*scale)-2*raw*Y/(N*scale**2))
    total=a['smooth_weight']*smooth;gh=np.zeros(3);stats=dict(smoothness=smooth)
    tree=cKDTree(Y) if N>256 else None
    central,cg,_=symmetry(X,np.eye(3),-np.eye(3),tree=tree)
    total+=a['prior_weight']*central;gx+=a['prior_weight']*cg;stats['central_symmetry']=central
    # One best-supported mirror / rotational hypothesis; never force every
    # possible group or a predefined object category. Their frame is optimized.
    raw_mirror_w=a.get('mirror_prior_weight')
    mirror_w=float(a['prior_weight']) if raw_mirror_w is None else float(raw_mirror_w)
    for family in ('mirror','rotation'):
        if family=='rotation' and a.get('axis_constraint') is not None:continue
        choices=[]
        for label,Q in a['symmetry_candidates'][family]:
            value,grad,frame_grad=symmetry(X,s['h'],Q,tree=tree);choices.append((value,grad,frame_grad,label))
        value,grad,frame_grad,label=min(choices,key=lambda item:item[0])
        fam_w=mirror_w if family=='mirror' else a['prior_weight']
        total+=fam_w*value;gx+=fam_w*grad;gh+=fam_w*frame_grad
        stats[family+'_symmetry']=value;stats[family+'_candidate']=label
    records=a['folds'];faces=a['faces'];tri=X[faces]
    e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0];cross=np.cross(e1,e2)
    length=np.maximum(np.linalg.norm(cross,axis=1),1e-12);normal=cross/length[:,None]
    fi,opposite,neighbour=records.T;triangle=faces[fi]
    w=X[opposite]-tri[fi,0];signed=np.sum(normal[fi]*w,axis=1)
    # Soft local convexity preference on all adjacent patches. Merely facing
    # a camera is not evidence that a fold is real. Strong image evidence can
    # still outweigh this weak prior for genuinely concave objects.
    active=np.ones(len(fi),bool);positive=np.maximum(signed,0)*active
    raw=float(np.mean(positive**2));convexity=raw/scale
    fac=2*positive/(len(records)*scale)
    dn=(w-normal[fi]*signed[:,None])/length[fi,None]
    db=np.cross(e2[fi],dn);dc=np.cross(dn,e1[fi]);da=-normal[fi]-db-dc
    cg=np.zeros_like(X)
    np.add.at(cg,opposite,fac[:,None]*normal[fi])
    for corner,derivative in enumerate((da,db,dc)):
        np.add.at(cg,triangle[:,corner],fac[:,None]*derivative)
    cg-=2*raw*Y/(N*scale**2)
    total+=a['prior_weight']*convexity;gx+=a['prior_weight']*cg
    stats['local_concavity']=convexity
    constraint=a.get('axis_constraint')
    if constraint is not None:
        from .axis_geometry import transverse_balance,surface_group_loss
        balance,bg,details=transverse_balance(X,faces,np.asarray(constraint['axis']))
        group,sg=surface_group_loss(X,faces,np.asarray(constraint['axis']),constraint['association'])
        total+=a['prior_weight']*(balance+group);gx+=a['prior_weight']*(bg+sg)
        stats.update(axis_transverse_balance=balance,axis_surface_group_error=group,
                     axis_rotation_order=constraint['order'],**details)
    compact_weight=a.get('compactness_weight',0.)
    if compact_weight:
        value,gradient,diagnostics=compactness(X,faces)
        total+=compact_weight*value;gx+=compact_weight*gradient
        stats.update(compactness=value,**diagnostics)
    eq_weight=float(a.get('edge_equalization_weight',0.))
    if eq_weight>0.:
        edges=a.get('edges')
        if edges is None:
            edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
        d_edge=X[edges[:,1]]-X[edges[:,0]]
        s_e=np.sum(d_edge*d_edge,axis=1)/scale
        r_e=s_e-float(np.mean(s_e))
        eq_raw=float(np.mean(r_e*r_e))
        total+=eq_weight*eq_raw
        g_s=2.0*r_e/len(edges)
        f_edge=(eq_weight*(2.0/scale)*g_s)[:,None]*d_edge
        np.add.at(gx,edges[:,1],f_edge)
        np.add.at(gx,edges[:,0],-f_edge)
        gx-=eq_weight*(4.0*eq_raw/(N*scale))*Y
        stats['edge_equalization']=eq_raw
    sp=a.get('support_plane')
    sp_w=float(a.get('support_plane_weight',0.))
    if sp is not None and sp.get('valid') and sp_w>0.:
        n_sp=np.asarray(sp['normal'],float)
        n_norm=float(np.linalg.norm(n_sp))
        if n_norm>1e-12:
            if abs(n_norm-1.0)>1e-12:n_sp=n_sp/n_norm
            d_off=float(sp.get('safe_offset',sp['offset']))
            h_v=X@n_sp-d_off
            pen=np.maximum(-h_v,0.0)
            sp_raw=float(np.mean(pen*pen))
            total+=sp_w*sp_raw
            gx-=(2.0*sp_w/N)*pen[:,None]*n_sp[None,:]
            stats['support_plane']=sp_raw
            stats['support_plane_cost']=sp_w*sp_raw
            stats['support_plane_penetrating']=int(np.sum(pen>0.0))
    return total,gx,gh,stats


def candidates():
    from .rotations import exp_rotation
    mirror=[];rotation=[]
    for i,axis in enumerate(np.eye(3)):
        mirror.append((f'frame_axis_{i}',np.eye(3)-2*np.outer(axis,axis)))
        for n in (2,3,4,5,6):
            rotation.append((f'frame_axis_{i}_order_{n}',exp_rotation(axis*(2*np.pi/n))))
    return dict(mirror=mirror,rotation=rotation)
