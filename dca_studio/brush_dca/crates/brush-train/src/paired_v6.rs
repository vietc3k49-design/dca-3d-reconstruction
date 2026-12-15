// DCA Studio fork, modified for DCA selection and training experiments.
//! Experimental paired Brush tail: RMS diagonal metric, directional same-camera secant.
use std::collections::HashMap;
use brush_render::MainBackend;
use burn::tensor::Tensor;

type T<const D:usize> = Tensor<MainBackend,D>;

pub(crate) struct Block<const D:usize> {
    sq: Option<T<D>>,
    carry: Option<T<D>>,
    by_camera: HashMap<usize,(T<1>,T<1>)>,
    k: usize,
}
impl<const D:usize> Default for Block<D> {
    fn default()->Self { Self { sq:None, carry:None, by_camera:HashMap::new(), k:0 } }
}
impl<const D:usize> Block<D> {
    pub fn at_lookahead(&self,x:T<D>)->T<D> {
        if let Some(d)=self.carry.clone(){x+d}else{x}
    }
    pub fn update(&mut self,x:T<D>,y:T<D>,p:T<D>,lr:f64,cam:usize,iter:u32,
                  coeff_scale:Option<T<D>>)->T<D>{
        // RMS is an adaptive diagonal metric (not the manuscript's fixed Q).
        // 0.3 caps momentum for the one-image stochastic objective.
        let pp=p.clone().powi_scalar(2);
        let v=self.sq.take().map_or_else(||pp.clone()*0.001,|v|v*0.999+pp.clone()*0.001);
        self.k+=1;
        let denom=(v.clone()/(1.0-0.999_f32.powi(self.k as i32))).sqrt().clamp_min(1e-12);
        self.sq=Some(v);
        let inv_q=if let Some(scale)=coeff_scale{scale*lr/denom}else{lr/denom};
        let dp=p.clone()*inv_q.clone();
        let xp=y.clone()-dp.clone();
        let a=3.0/(self.k as f32+3.0);
        // Only pair gradients after the time-varying loss regularizer is off. Keep a
        // fixed 4096-coordinate sketch per camera/block for low retention cost.
        let theta=if iter>=2160 {
            let fy=y.flatten::<1>(0,D-1);
            let n=fy.dims()[0].min(4096);
            let ys=fy.slice([0..n]);
            let ps=p.flatten::<1>(0,D-1).slice([0..n]);
            let q=inv_q.flatten::<1>(0,D-1).slice([0..n]).recip();
            let previous=self.by_camera.insert(cam,(ys.clone(),ps.clone()));
            if let Some((old_y,old_p))=previous{
                let dy=ys-old_y;
                let num=((ps-old_p)*dy.clone()).sum();
                let den=(q*dy.powi_scalar(2)).sum().clamp_min(1e-18);
                (1.0-(num/den).clamp(-1.0,1.0))*0.5
            }else{T::<1>::full([1],0.5,&xp.device())}
        } else {T::<1>::full([1],0.5,&xp.device())};
        let correction=dp * theta.reshape([1;D]) * (a*0.5);
        let momentum=(xp.clone()-x)*(1.0-a).min(0.30);
        self.carry=Some((momentum-correction).clamp(-2.0*lr,2.0*lr));
        xp
    }
}

#[derive(Default)]
pub(crate) struct State {
 pub means:Block<2>, pub rotations:Block<2>, pub scales:Block<2>,
 pub coeffs:Block<3>, pub opacity:Block<1>,
}

#[derive(Default)]
pub(crate) struct Diagonal<const D:usize> {
    rms: Option<T<D>>,
    prev: Option<(usize,T<D>,T<D>)>,
}
impl<const D:usize> Diagonal<D> {
    pub fn direction(&mut self,x:T<D>,p:T<D>,lr:f64,cam:usize,iter:u32,
                     secant:bool,scale:Option<T<D>>) -> (T<D>,Option<(T<1>,T<1>)>) {
        let gg=p.clone().powi_scalar(2);

        let v=self.rms.take().map_or_else(||gg.clone(),|old|old*0.96+gg.clone()*0.04);
        let d=v.clone().sqrt().max_pair(p.clone().abs()*0.5).clamp_min(1e-5);
        self.rms=Some(v);
        let inv=if let Some(s)=scale { s*lr/d } else { lr/d };
        let paired=if secant && iter%2==1 {
            self.prev.take().and_then(|(c,oldx,oldg)| if c==cam {
                let dx=x.clone()-oldx;
                Some((((p.clone()-oldg)*dx.clone()).sum(),(dx.powi_scalar(2)/inv.clone()).sum()))
            } else { None })
        } else {
            self.prev=if secant {Some((cam,x,p.clone()))} else {None};
            None
        };
        (-p*inv,paired)
    }
}
#[derive(Default)]
pub(crate) struct DenseState {
    pub means:Diagonal<2>, pub rotations:Diagonal<2>, pub scales:Diagonal<2>,
    pub coeffs:Diagonal<3>, pub opacity:Diagonal<1>,
}
