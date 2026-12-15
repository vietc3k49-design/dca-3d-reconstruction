// DCA Studio fork, modified for DCA selection and training experiments.
use crate::{
    adam_scaled::{AdamScaled, AdamScaledConfig, AdamState},
    config::TrainConfig,
    msg::{RefineStats, TrainStepStats},
    multinomial::multinomial_sample,
    quat_vec::quaternion_vec_multiply,
    ssim::Ssim,
    stats::RefineRecord,
};

use brush_dataset::scene::SceneBatch;
use brush_render::{
    MainBackend,
    gaussian_splats::{Splats, inverse_sigmoid},
};
use brush_render::{bounding_box::BoundingBox, sh::sh_coeffs_for_degree};
use brush_render_bwd::burn_glue::SplatForwardDiff;
use burn::{
    backend::{
        Autodiff,
        wgpu::{WgpuDevice, WgpuRuntime},
    },
    lr_scheduler::{
        LrScheduler,
        exponential::{ExponentialLrScheduler, ExponentialLrSchedulerConfig},
    },
    module::ParamId,
    optim::{GradientsParams, Optimizer, adaptor::OptimizerAdaptor, record::AdaptorRecord},
    prelude::Backend,
    tensor::{
        Bool, Distribution, Tensor, TensorData, TensorPrimitive, activation::sigmoid,
        backend::AutodiffBackend, s,
    },
};

use burn_cubecl::cubecl::Runtime;
use glam::Vec3;
use hashbrown::{HashMap, HashSet};
use std::f64::consts::SQRT_2;
use tracing::trace_span;

#[path = "phase_a.rs"]
mod phase_a;

const MIN_OPACITY: f32 = 2.0 / 255.0;

type DiffBackend = Autodiff<MainBackend>;
type OptimizerType = OptimizerAdaptor<AdamScaled, Splats<DiffBackend>, DiffBackend>;

pub struct SplatTrainer {
    config: TrainConfig,
    sched_mean: ExponentialLrScheduler,
    sched_scale: ExponentialLrScheduler,
    refine_record: Option<RefineRecord<MainBackend>>,
    optim: Option<OptimizerType>,
    paired: bool,
    paired_v6: Option<crate::paired_v6::State>,
    diag_dense: Option<crate::paired_v6::DenseState>,
    diag_secant: bool,
    select_mode: Option<&'static str>,
    k_plan: Option<HashMap<u32, u32>>,

    ssim: Option<Ssim<DiffBackend>>,

    bounds: BoundingBox,

    #[cfg(not(target_family = "wasm"))]
    lpips: Option<lpips::LpipsModel<DiffBackend>>,
}

fn inv_sigmoid<B: Backend>(x: Tensor<B, 1>) -> Tensor<B, 1> {
    (x.clone() / (1.0f32 - x)).log()
}

fn create_default_optimizer() -> OptimizerType {
    AdamScaledConfig::new().with_epsilon(1e-15).init()
}

fn parse_select_mode() -> Option<&'static str> {
    match std::env::var("BRUSH_SELECT") {
        Ok(v) if !v.is_empty() => match v.as_str() {
            "brush" => Some("brush"),
            "topk" => Some("topk"),
            "dca" => Some("dca"),
            "free" => Some("free"),
            other => panic!("Invalid BRUSH_SELECT='{other}', expected brush, topk, dca, or free"),
        },
        _ => None,
    }
}

fn load_k_plan() -> Option<HashMap<u32, u32>> {
    let path = std::env::var("BRUSH_K_PLAN").ok()?;
    let path = path.trim();
    if path.is_empty() {
        return None;
    }
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("Failed to read BRUSH_K_PLAN '{path}': {e}"));
    let mut plan = HashMap::new();
    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let (iter_str, k_str) = line
            .split_once(',')
            .unwrap_or_else(|| panic!("Invalid BRUSH_K_PLAN line {}: '{line}'", line_idx + 1));
        let iter: u32 = iter_str
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("Invalid iter in BRUSH_K_PLAN line {}: {e}", line_idx + 1));
        let k: u32 = k_str
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("Invalid k in BRUSH_K_PLAN line {}: {e}", line_idx + 1));
        plan.insert(iter, k);
    }
    Some(plan)
}

const BOUND_PERCENTILE: f32 = 0.75;

impl SplatTrainer {
    pub async fn new<B: Backend>(
        config: &TrainConfig,
        device: &WgpuDevice,
        init_splats: Splats<B>,
    ) -> Self {
        let decay = (config.lr_mean_end / config.lr_mean).powf(1.0 / config.total_steps as f64);
        let lr_mean = ExponentialLrSchedulerConfig::new(config.lr_mean, decay);

        let decay = (config.lr_scale_end / config.lr_scale).powf(1.0 / config.total_steps as f64);
        let lr_scale = ExponentialLrSchedulerConfig::new(config.lr_scale, decay);

        const SSIM_WINDOW_SIZE: usize = 11; // Could be configurable but meh, rather keep consistent.
        let ssim = (config.ssim_weight > 0.0).then(|| Ssim::new(SSIM_WINDOW_SIZE, 3, device));

        let bounds = init_splats.get_bounds(BOUND_PERCENTILE).await;
        let select_mode = parse_select_mode();
        let k_plan = select_mode
            .filter(|&mode| mode != "free")
            .and_then(|_| load_k_plan());

        Self {
            config: config.clone(),
            sched_mean: lr_mean.init().expect("Mean lr schedule must be valid."),
            sched_scale: lr_scale.init().expect("Scale lr schedule must be valid."),
            optim: None,
            paired: std::env::var_os("BRUSH_PAIRED_MODE").is_some(),
            paired_v6: (std::env::var("BRUSH_PAIRED_MODE").as_deref()==Ok("v6_secant")).then(Default::default),
            diag_dense: matches!(std::env::var("BRUSH_DIAG_BENCH").as_deref(),Ok("dca"|"v6")).then(Default::default),
            diag_secant: std::env::var("BRUSH_DIAG_BENCH").as_deref()==Ok("v6"),
            select_mode,
            k_plan,
            refine_record: None,
            ssim,
            bounds,
            #[cfg(not(target_family = "wasm"))]
            lpips: (config.lpips_loss_weight > 0.0).then(|| lpips::load_vgg_lpips(device)),
        }
    }

    pub fn step(
        &mut self,
        iter: u32,
        batch: &SceneBatch<DiffBackend>,
        splats: Splats<DiffBackend>,
    ) -> (Splats<DiffBackend>, TrainStepStats<MainBackend>) {
        let _span = trace_span!("Train step").entered();

        let mut splats = splats;
        let paired_x=if let Some(v)=&self.paired_v6 {
            let x=splats.clone();
            macro_rules! at { ($field:ident,$block:ident) => {
              splats.$field=splats.$field.map(|t|Tensor::from_inner(v.$block.at_lookahead(t.inner())).require_grad());
            }; }
            at!(means,means);at!(rotation,rotations);at!(log_scales,scales);
            at!(sh_coeffs,coeffs);at!(raw_opacity,opacity);
            Some(x)
        }else{None};

        let [img_h, img_w, _] = batch.img_tensor.dims();
        let camera = &batch.camera;

        let (pred_image, aux, refine_weight_holder) = trace_span!("Forward").in_scope(|| {
            // Could generate a random background color, but so far
            // results just seem worse.
            let background = Vec3::ZERO;

            let diff_out = <DiffBackend as SplatForwardDiff<_>>::render_splats(
                camera,
                glam::uvec2(img_w as u32, img_h as u32),
                splats.means.val().into_primitive().tensor(),
                splats.log_scales.val().into_primitive().tensor(),
                splats.rotation.val().into_primitive().tensor(),
                splats.sh_coeffs.val().into_primitive().tensor(),
                splats.raw_opacity.val().into_primitive().tensor(),
                background,
            );

            let img = Tensor::from_primitive(TensorPrimitive::Float(diff_out.img));

            #[cfg(any(feature = "debug-validation", test))]
            {
                splats.validate_values();
                diff_out.aux.validate_values();
            }

            (img, diff_out.aux, diff_out.refine_weight_holder)
        });

        let train_t = (iter as f32 / self.config.total_steps as f32).clamp(0.0, 1.0);
        let aux_loss_weight = (self.config.aux_loss_time - train_t).clamp(0.0, 1.0);
        let median_scale = self.bounds.median_size();

        let num_visible = aux.num_visible().inner();
        let num_intersections = aux.num_intersections().inner();

        let pred_rgb = pred_image.clone().slice(s![.., .., 0..3]);
        let gt_rgb = batch.img_tensor.clone().slice(s![.., .., 0..3]);
        let visible: Tensor<_, 1> = Tensor::from_primitive(TensorPrimitive::Float(aux.visible));

        let loss = trace_span!("Calculate losses").in_scope(|| {
            let l1_rgb = (pred_rgb.clone() - gt_rgb.clone()).abs();

            let total_err = if let Some(ssim) = &self.ssim {
                let ssim_err = ssim.ssim(pred_rgb.clone(), gt_rgb.clone());
                l1_rgb * (1.0 - self.config.ssim_weight) - (ssim_err * self.config.ssim_weight)
            } else {
                l1_rgb
            };

            let total_err = if batch.has_alpha() {
                let alpha_input = batch.img_tensor.clone().slice(s![.., .., 3..4]);

                if batch.alpha_is_mask {
                    total_err * alpha_input
                } else {
                    let pred_alpha = pred_image.clone().slice(s![.., .., 3..4]);
                    total_err + (alpha_input - pred_alpha).abs() * self.config.match_alpha_weight
                }
            } else {
                total_err
            };

            let loss = total_err.mean();

            // TODO: Support masked lpips.
            #[cfg(not(target_family = "wasm"))]
            let loss = if let Some(lpips) = &self.lpips {
                loss + lpips.lpips(pred_rgb.unsqueeze_dim(0), gt_rgb.unsqueeze_dim(0))
                    * self.config.lpips_loss_weight
            } else {
                loss
            };

            let opac_loss_weight = self.config.opac_loss_weight * aux_loss_weight;

            // Invisible splats still have a loss. Otherwise, they would never die off.
            let vis_weight = visible.clone() + 1e-3;

            let loss = if opac_loss_weight > 0.0 {
                loss + (splats.raw_opacity.val() * vis_weight.clone()).sum() * opac_loss_weight
            } else {
                loss
            };

            let scale_loss_weight = self.config.scale_loss_weight * aux_loss_weight / median_scale;
            if scale_loss_weight > 0.0 {
                // Scale loss is the sum of the squared differences between the
                // predicted scale and the target scale.
                let scale_loss = (splats.scales() * vis_weight.unsqueeze_dim(1)).sum();
                loss + scale_loss * scale_loss_weight
            } else {
                loss
            }
        });

        let mut grads = trace_span!("Backward pass").in_scope(|| loss.backward());

        #[cfg(any(feature = "debug-validation", test))]
        {
            brush_render::validation::validate_splat_gradients(&splats, &grads);
        }

        if !self.paired {trace_span!("Housekeeping").in_scope(|| {
            // Get the xy gradient norm from the dummy tensor.
            let refine_weight = refine_weight_holder
                .grad_remove(&mut grads)
                .expect("XY gradients need to be calculated.");
            let device = splats.device();
            let num_splats = splats.num_splats();
            let record = self
                .refine_record
                .get_or_insert_with(|| RefineRecord::new(num_splats, &device));
            record.gather_stats(refine_weight, visible.clone().inner());
        });}

        let (lr_mean, lr_rotation, lr_scale, lr_coeffs, lr_opac) = (
            self.sched_mean.step() * median_scale as f64,
            self.config.lr_rotation,
            // Scale is relative to the scene scale, but the exp() activation function
            // means "offsetting" all values also solves the learning rate scaling.
            self.sched_scale.step(),
            self.config.lr_coeffs_dc,
            self.config.lr_opac,
        );


        if let Some(v)=&mut self.diag_dense {
            let coefficient_count=sh_coeffs_for_degree(splats.sh_degree()) as usize;
            let mut sh_scale=vec![1.0/self.config.lr_coeffs_sh_scale;coefficient_count];
            sh_scale[0]=1.0;
            let cc=Tensor::<MainBackend,1>::from_floats(sh_scale.as_slice(),&splats.device()).reshape([1,coefficient_count,1]);
            let use_secant=self.diag_secant && aux_loss_weight==0.0;
            macro_rules! get_dir { ($field:ident,$block:ident,$rate:expr,$scale:expr) => {{
                let x=splats.$field.val();
                let g=x.grad_remove(&mut grads).expect("diagonal DCA gradient");
                v.$block.direction(x.inner(),g,$rate,batch.camera_index,iter,use_secant,$scale)
            }}; }
            let (a,sa)=get_dir!(means,means,lr_mean,None);
            let (b,sb)=get_dir!(rotation,rotations,lr_rotation,None);
            let (c,sc)=get_dir!(log_scales,scales,lr_scale,None);
            let (d,sd)=get_dir!(sh_coeffs,coeffs,lr_coeffs,Some(cc));
            let (e,se)=get_dir!(raw_opacity,opacity,lr_opac,None);
            let multiplier=match (sa,sb,sc,sd,se) {
                (Some((n1,d1)),Some((n2,d2)),Some((n3,d3)),Some((n4,d4)),Some((n5,d5)))=>{
                    let den=d1+d2+d3+d4+d5;
                    let num=n1+n2+n3+n4+n5;
                    let valid=den.clone().greater_elem(1e-12).bool_and(den.clone().abs().lower_elem(f32::MAX)).bool_and(num.clone().abs().lower_elem(f32::MAX));
                    let theta=(1.0-(num/den.clamp_min(1e-12)).clamp(-1.0,1.0))*0.5;
                    let theta=Tensor::<MainBackend,1>::zeros([1],&splats.device()).mask_where(valid,theta);
                    Some(theta+1.0)
                },
                _=>None,
            };
            macro_rules! apply_dir { ($field:ident,$dx:expr,$rank:expr) => {{
                let delta=if let Some(t)=multiplier.clone() {$dx*t.reshape([1;$rank])}else{$dx};
                splats.$field=splats.$field.map(|x|Tensor::from_inner(x.inner()+delta).require_grad());
            }}; }
            apply_dir!(means,a,2); apply_dir!(rotation,b,2); apply_dir!(log_scales,c,2);
            apply_dir!(sh_coeffs,d,3); apply_dir!(raw_opacity,e,1);
        } else if let (Some(v),Some(x))=(&mut self.paired_v6,paired_x) {
            let count=sh_coeffs_for_degree(splats.sh_degree()) as usize;
            let mut sh_scale=vec![1.0/self.config.lr_coeffs_sh_scale;count];
            sh_scale[0]=1.0;
            let cc=Tensor::<MainBackend,1>::from_floats(sh_scale.as_slice(),&splats.device()).reshape([1,count,1]);
            macro_rules! upd { ($field:ident,$block:ident,$rate:expr,$scale:expr) => {{
              let y=splats.$field.val();
              let p=y.grad_remove(&mut grads).expect("paired optimizer gradient");
              let next=v.$block.update(x.$field.val().inner(),y.inner(),p,$rate,batch.camera_index,iter,$scale);
              splats.$field=splats.$field.map(|_|Tensor::from_inner(next).require_grad());
            }}; }
            upd!(means,means,lr_mean,None);upd!(rotation,rotations,lr_rotation,None);
            upd!(log_scales,scales,lr_scale,None);upd!(sh_coeffs,coeffs,lr_coeffs,Some(cc));
            upd!(raw_opacity,opacity,lr_opac,None);
        }else{
        let optimizer = self.optim.get_or_insert_with(|| {
            let sh_degree = splats.sh_degree();
            let device = splats.device();

            let coeff_count = sh_coeffs_for_degree(sh_degree) as i32;
            let sh_size = coeff_count;
            let mut sh_lr_scales = vec![1.0];
            for _ in 1..sh_size {
                sh_lr_scales.push(1.0 / self.config.lr_coeffs_sh_scale);
            }
            let sh_lr_scales = Tensor::<_, 1>::from_floats(sh_lr_scales.as_slice(), &device)
                .reshape([1, coeff_count, 1]);

            create_default_optimizer().load_record(HashMap::from([(
                splats.sh_coeffs.id,
                AdaptorRecord::from_state(AdamState {
                    momentum: None,
                    scaling: Some(sh_lr_scales),
                }),
            )]))
        });

        splats = trace_span!("Optimizer step").in_scope(|| {
            splats = trace_span!("SH Coeffs step").in_scope(|| {
                let grad_coeff =
                    GradientsParams::from_params(&mut grads, &splats, &[splats.sh_coeffs.id]);
                optimizer.step(lr_coeffs, splats, grad_coeff)
            });
            splats = trace_span!("Rotation step").in_scope(|| {
                let grad_rot =
                    GradientsParams::from_params(&mut grads, &splats, &[splats.rotation.id]);
                optimizer.step(lr_rotation, splats, grad_rot)
            });
            splats = trace_span!("Scale step").in_scope(|| {
                let grad_scale =
                    GradientsParams::from_params(&mut grads, &splats, &[splats.log_scales.id]);
                optimizer.step(lr_scale, splats, grad_scale)
            });
            splats = trace_span!("Mean step").in_scope(|| {
                let grad_means =
                    GradientsParams::from_params(&mut grads, &splats, &[splats.means.id]);
                optimizer.step(lr_mean, splats, grad_means)
            });
            splats = trace_span!("Opacity step").in_scope(|| {
                let grad_opac =
                    GradientsParams::from_params(&mut grads, &splats, &[splats.raw_opacity.id]);
                optimizer.step(lr_opac, splats, grad_opac)
            });
            splats
        });

        }
        let mean_noise_weight_scale = self.config.mean_noise_weight;
        let device = splats.device();
        // Add random noise. Only do this in the growth phase, otherwise
        // let the splats settle in without noise, not much point in exploring regions anymore.
        // trace_span!("Noise means").in_scope(|| {
        let inv_opac: Tensor<_, 1> = 1.0 - splats.opacities();
        let noise_weight = inv_opac.inner().powi_scalar(100.0).clamp(0.0, 1.0);
        // Only noise gaussians visible in this step. Otherwise, areas not commonly
        // visible slowly degrade over time.
        let noise_weight = noise_weight.unsqueeze_dim(1);
        let samples = quaternion_vec_multiply(
            splats.rotations_normed().inner(),
            Tensor::random(
                [splats.num_splats() as usize, 3],
                Distribution::Normal(0.0, 1.0),
                &device,
            ) * splats.scales().inner(),
        );
        // Only allow noised gaussians to travel at most the entire extent of the current bounds.
        let max_noise = median_scale * 0.25;
        let noise_weight = noise_weight * (lr_mean as f32 * mean_noise_weight_scale);

        splats.means = splats.means.map(|m| {
            Tensor::from_inner(m.inner() + (samples * noise_weight).clamp(-max_noise, max_noise))
                .require_grad()
        });

        let stats = TrainStepStats {
            pred_image: pred_image.inner(),
            num_visible,
            num_intersections,
            loss: loss.inner(),
            lr_mean,
            lr_rotation,
            lr_scale,
            lr_coeffs,
            lr_opac,
        };

        (splats, stats)
    }

    pub async fn refine_if_needed(
        &mut self,
        iter: u32,
        splats: Splats<DiffBackend>,
    ) -> (Splats<DiffBackend>, Option<RefineStats>) {
        if self.paired || iter == 0 || !iter.is_multiple_of(self.config.refine_every) {
            return (splats, None);
        }

        let device = splats.means.device();
        let client = WgpuRuntime::client(&device);
        client.memory_cleanup();

        // If not refining, update splat to step with gradients applied.
        // Prune dead splats. This ALWAYS happen even if we're not "refining" anymore.
        let mut record = self
            .optim
            .take()
            .unwrap_or_else(create_default_optimizer)
            .to_record();
        let refiner = self
            .refine_record
            .take()
            .expect("Can only refine if refine stats are initialized");
        let alpha_mask = splats
            .raw_opacity
            .val()
            .inner()
            .lower_elem(inverse_sigmoid(MIN_OPACITY));
        let scale_mask = splats
            .log_scales
            .val()
            .inner()
            .lower_elem(-15.0)
            .any_dim(1)
            .squeeze(1);

        // Remove splats that are way out of bounds.
        let center = self.bounds.center;
        let bound_center =
            Tensor::<_, 1>::from_floats([center.x, center.y, center.z], &device).reshape([1, 3]);
        let splat_dists = splats.means.val().inner() - bound_center;
        let bound_mask = splat_dists
            .abs()
            .greater_elem(self.bounds.median_size() * 10.0)
            .any_dim(1)
            .squeeze(1);
        let prune_mask = alpha_mask.bool_or(scale_mask).bool_or(bound_mask);

        let (mut splats, refiner, pruned_count) =
            prune_points(splats, &mut record, refiner, prune_mask).await;
        let mut add_indices = HashSet::new();

        // Replace dead gaussians.
        if pruned_count > 0 {
            // Sample weighted by opacity.
            let resampled_weights = splats.opacities().inner();
            let resampled_weights = resampled_weights
                .into_data_async()
                .await
                .into_vec::<f32>()
                .expect("Failed to read weights");
            let resampled_inds = crate::multinomial::sample_stream(&resampled_weights, pruned_count, u64::from(iter)*2);
            add_indices.extend(resampled_inds);
        }

        if let Some(mode) = self.select_mode {
            let (eligible, requested, actual, selection_us) = if iter < self.config.growth_stop_iter
            {
                if mode == "free" {
                    let counts = refiner.weight_counts.clamp_min(1.0);
                    let norm_grad = refiner.refine_weight_norm / counts;
                    let above_threshold = norm_grad
                        .clone()
                        .greater_elem(self.config.growth_grad_threshold);
                    let weights =
                        above_threshold.float() * (norm_grad / self.config.growth_grad_threshold);
                    let mut weights = weights
                        .into_data_async()
                        .await
                        .into_vec::<f32>()
                        .expect("Failed to read weights");

                    for &idx in &add_indices {
                        if let Ok(i) = usize::try_from(idx) {
                            if let Some(w) = weights.get_mut(i) {
                                *w = 0.0;
                            }
                        }
                    }

                    let mut eligible = 0usize;
                    for w in &mut weights {
                        if w.is_finite() && *w > 0.0 {
                            eligible += 1;
                        } else {
                            *w = 0.0;
                        }
                    }

                    let requested = eligible;
                    if eligible > 0 {
                        let t0 = std::time::Instant::now();
                        let xyz = splats
                            .means
                            .val()
                            .inner()
                            .into_data_async()
                            .await
                            .into_vec::<f32>()
                            .expect("Failed to read means");
                        let growth_inds = phase_a::choose_free(&weights, &xyz);
                        let selection_us = t0.elapsed().as_micros();
                        let before_growth = add_indices.len();
                        add_indices.extend(growth_inds);
                        let actual = add_indices.len() - before_growth;
                        (eligible, requested, actual, selection_us)
                    } else {
                        (0, 0, 0, 0)
                    }
                } else {
                    let above_threshold = refiner.above_threshold(self.config.growth_grad_threshold);

                    let cur_splats = splats.num_splats() + add_indices.len() as u32;
                    let cap = self.config.max_splats.saturating_sub(cur_splats);

                    let raw_requested = if let Some(plan) = &self.k_plan {
                        *plan.get(&iter).expect("missing K for this step")
                    } else {
                        let threshold_count = above_threshold
                            .clone()
                            .int()
                            .sum()
                            .into_scalar_async()
                            .await as u32;
                        let grow_count = (threshold_count as f32
                            * self.config.growth_select_fraction)
                            .round() as u32;
                        grow_count.saturating_sub(pruned_count)
                    };
                    let requested = raw_requested.min(cap) as usize;

                    let weights = above_threshold.float() * refiner.refine_weight_norm;
                    let mut weights = weights
                        .into_data_async()
                        .await
                        .into_vec::<f32>()
                        .expect("Failed to read weights");

                    // Brush samples then unions. Replay its realized net growth in the other arms.
                    for &idx in add_indices.iter().filter(|_| mode != "brush") {
                        if let Ok(i) = usize::try_from(idx) {
                            if let Some(w) = weights.get_mut(i) {
                                *w = 0.0;
                            }
                        }
                    }

                    let mut eligible = 0usize;
                    for w in &mut weights {
                        if w.is_finite() && *w > 0.0 {
                            eligible += 1;
                        } else {
                            *w = 0.0;
                        }
                    }

                    let k = requested.min(eligible);
                    if k > 0 {
                        let t0 = std::time::Instant::now();
                        let growth_inds = match mode {
                            "brush" => crate::multinomial::sample_stream(&weights, k as u32, u64::from(iter)*2+1),
                            "topk" => phase_a::choose("topk", &weights, &[], k),
                            "dca" => {
                                let xyz = splats
                                    .means
                                    .val()
                                    .inner()
                                    .into_data_async()
                                    .await
                                    .into_vec::<f32>()
                                    .expect("Failed to read means");
                                phase_a::choose("dca", &weights, &xyz, k)
                            }
                            _ => unreachable!(),
                        };
                        let selection_us = t0.elapsed().as_micros();
                        let before_growth = add_indices.len();
                        add_indices.extend(growth_inds);
                        let actual = add_indices.len() - before_growth;
                        (eligible, requested, actual, selection_us)
                    } else {
                        (eligible, requested, 0, 0)
                    }
                }
            } else {
                (0, 0, 0, 0)
            };
            #[allow(clippy::print_stderr)]
            {
                eprintln!("PHASEA,{iter},{eligible},{requested},{actual},{selection_us}");
            }
        } else if iter < self.config.growth_stop_iter {
            let above_threshold = refiner.above_threshold(self.config.growth_grad_threshold);

            let threshold_count = above_threshold
                .clone()
                .int()
                .sum()
                .into_scalar_async()
                .await as u32;

            let grow_count =
                (threshold_count as f32 * self.config.growth_select_fraction).round() as u32;

            let sample_high_grad = grow_count.saturating_sub(pruned_count);

            // Only grow to the max nr. of splats.
            let cur_splats = splats.num_splats() + add_indices.len() as u32;
            let grow_count = sample_high_grad.min(self.config.max_splats - cur_splats);

            // If still growing, sample from indices which are over the threshold.
            if grow_count > 0 {
                let weights = above_threshold.float() * refiner.refine_weight_norm;
                let weights = weights
                    .into_data_async()
                    .await
                    .into_vec::<f32>()
                    .expect("Failed to read weights");
                let growth_inds = multinomial_sample(&weights, grow_count);
                add_indices.extend(growth_inds);
            }
        }

        let refine_count = add_indices.len();
        #[allow(clippy::print_stderr)]
        if self.select_mode.is_some() { eprintln!("PHASECOUNT,{iter},{pruned_count},{refine_count}"); }
        splats = self.refine_splats(&device, record, splats, add_indices);
        if (pruned_count>0 || refine_count>0) && self.diag_dense.is_some() { self.diag_dense=Some(Default::default()); }

        // Update current bounds to 90th percentile of splats.
        self.bounds = splats.clone().get_bounds(BOUND_PERCENTILE).await;

        client.memory_cleanup();

        (
            splats,
            Some(RefineStats {
                num_added: refine_count as u32,
                num_pruned: pruned_count,
            }),
        )
    }

    fn refine_splats(
        &mut self,
        device: &WgpuDevice,
        mut record: HashMap<ParamId, AdaptorRecord<AdamScaled, DiffBackend>>,
        mut splats: Splats<DiffBackend>,
        add_indices: HashSet<i32>,
    ) -> Splats<DiffBackend> {
        let refine_count = add_indices.len();

        if refine_count > 0 {
            let mut ordered: Vec<i32> = add_indices.into_iter().collect();
            if self.select_mode.is_some() { ordered.sort_unstable(); }
            let refine_inds = Tensor::from_data(
                TensorData::new(ordered, [refine_count]),
                device,
            );

            let cur_means = splats.means.val().inner().select(0, refine_inds.clone());
            let cur_rots = splats
                .rotations_normed()
                .inner()
                .select(0, refine_inds.clone());
            let cur_log_scale = splats
                .log_scales
                .val()
                .inner()
                .select(0, refine_inds.clone());
            let cur_coeff = splats
                .sh_coeffs
                .val()
                .inner()
                .select(0, refine_inds.clone());
            let cur_raw_opac = splats
                .raw_opacity
                .val()
                .inner()
                .select(0, refine_inds.clone());

            let cur_opac = sigmoid(cur_raw_opac.clone());
            let inv_opac: Tensor<_, 1> = 1.0 - cur_opac;
            let new_opac: Tensor<_, 1> = 1.0 - inv_opac.sqrt();
            let new_raw_opac = inv_sigmoid(new_opac.clamp(1e-24, 1.0 - 1e-24));

            // Scatter needs [N, 3] indices for means and scales.
            let refine_inds_2d = refine_inds.clone().unsqueeze_dim(1).repeat_dim(1, 3);

            let (scale_div, samples) = if self.select_mode == Some("free") {
                let major_axis = cur_log_scale.clone().argmax(1);
                let axis_mask = Tensor::zeros_like(&cur_log_scale).scatter(
                    1,
                    major_axis,
                    Tensor::ones([refine_count, 1], device),
                );
                let scale_div = axis_mask.clone() * SQRT_2.ln();
                let local_offset = axis_mask * (cur_log_scale.clone().exp() / SQRT_2);
                let samples = quaternion_vec_multiply(cur_rots.clone(), local_offset);
                (scale_div, samples)
            } else {
                // The amount to offset the scale and opacity should maybe depend on how far away we have sampled these gaussians,
                // but a fixed amount seems to work ok. The only note is that divide by _less_ than SQRT(2) seems to exponentially
                // blow up, as more 'mass' is added each refine.
                let scale_div = Tensor::ones_like(&cur_log_scale) * SQRT_2.ln();
                let samples = quaternion_vec_multiply(
                    cur_rots.clone(),
                    Tensor::random([refine_count, 3], Distribution::Normal(0.0, 0.5), device)
                        * cur_log_scale.clone().exp(),
                );
                (scale_div, samples)
            };

            // Shrink & offset existing splats.
            splats.means = splats.means.map(|m| {
                let new_means = m
                    .inner()
                    .scatter(0, refine_inds_2d.clone(), -samples.clone());
                Tensor::from_inner(new_means).require_grad()
            });
            splats.log_scales = splats.log_scales.map(|s| {
                let new_scales = s
                    .inner()
                    .scatter(0, refine_inds_2d.clone(), -scale_div.clone());
                Tensor::from_inner(new_scales).require_grad()
            });
            splats.raw_opacity = splats.raw_opacity.map(|m| {
                let difference = new_raw_opac.clone() - cur_raw_opac.clone();
                let new_opacities = m.inner().scatter(0, refine_inds.clone(), difference);
                Tensor::from_inner(new_opacities).require_grad()
            });

            // Concatenate new splats.
            let sh_dim = splats.sh_coeffs.dims()[1];
            splats = map_splats_and_opt(
                splats,
                &mut record,
                |x| Tensor::cat(vec![x, cur_means + samples], 0),
                |x| Tensor::cat(vec![x, cur_rots], 0),
                |x| Tensor::cat(vec![x, cur_log_scale - scale_div], 0),
                |x| Tensor::cat(vec![x, cur_coeff], 0),
                |x| Tensor::cat(vec![x, new_raw_opac], 0),
                |x| Tensor::cat(vec![x, Tensor::zeros([refine_count, 3], device)], 0),
                |x| Tensor::cat(vec![x, Tensor::zeros([refine_count, 4], device)], 0),
                |x| Tensor::cat(vec![x, Tensor::zeros([refine_count, 3], device)], 0),
                |x| Tensor::cat(vec![x, Tensor::zeros([refine_count, sh_dim, 3], device)], 0),
                |x| Tensor::cat(vec![x, Tensor::zeros([refine_count], device)], 0),
            );
        }
        self.optim = Some(create_default_optimizer().load_record(record));
        splats
    }
}

fn map_splats_and_opt(
    mut splats: Splats<DiffBackend>,
    record: &mut HashMap<ParamId, AdaptorRecord<AdamScaled, DiffBackend>>,
    map_mean: impl FnOnce(Tensor<MainBackend, 2>) -> Tensor<MainBackend, 2>,
    map_rotation: impl FnOnce(Tensor<MainBackend, 2>) -> Tensor<MainBackend, 2>,
    map_scale: impl FnOnce(Tensor<MainBackend, 2>) -> Tensor<MainBackend, 2>,
    map_coeffs: impl FnOnce(Tensor<MainBackend, 3>) -> Tensor<MainBackend, 3>,
    map_opac: impl FnOnce(Tensor<MainBackend, 1>) -> Tensor<MainBackend, 1>,

    map_opt_mean: impl Fn(Tensor<MainBackend, 2>) -> Tensor<MainBackend, 2>,
    map_opt_rotation: impl Fn(Tensor<MainBackend, 2>) -> Tensor<MainBackend, 2>,
    map_opt_scale: impl Fn(Tensor<MainBackend, 2>) -> Tensor<MainBackend, 2>,
    map_opt_coeffs: impl Fn(Tensor<MainBackend, 3>) -> Tensor<MainBackend, 3>,
    map_opt_opac: impl Fn(Tensor<MainBackend, 1>) -> Tensor<MainBackend, 1>,
) -> Splats<DiffBackend> {
    splats.means = splats
        .means
        .map(|x| Tensor::from_inner(map_mean(x.inner())).require_grad());
    map_opt(splats.means.id, record, &map_opt_mean);

    splats.rotation = splats
        .rotation
        .map(|x| Tensor::from_inner(map_rotation(x.inner())).require_grad());
    map_opt(splats.rotation.id, record, &map_opt_rotation);

    splats.log_scales = splats
        .log_scales
        .map(|x| Tensor::from_inner(map_scale(x.inner())).require_grad());
    map_opt(splats.log_scales.id, record, &map_opt_scale);

    splats.sh_coeffs = splats
        .sh_coeffs
        .map(|x| Tensor::from_inner(map_coeffs(x.inner())).require_grad());
    map_opt(splats.sh_coeffs.id, record, &map_opt_coeffs);

    splats.raw_opacity = splats
        .raw_opacity
        .map(|x| Tensor::from_inner(map_opac(x.inner())).require_grad());
    map_opt(splats.raw_opacity.id, record, &map_opt_opac);

    splats
}

fn map_opt<B: AutodiffBackend, const D: usize>(
    param_id: ParamId,
    record: &mut HashMap<ParamId, AdaptorRecord<AdamScaled, B>>,
    map_opt: &impl Fn(Tensor<B::InnerBackend, D>) -> Tensor<B::InnerBackend, D>,
) {
    if record.is_empty() { return; } // Diagonal mode stores its state separately.
    let mut state: AdamState<_, D> = record
        .remove(&param_id)
        .expect("failed to get optimizer record")
        .into_state();

    state.momentum = state.momentum.map(|mut moment| {
        moment.moment_1 = map_opt(moment.moment_1);
        moment.moment_2 = map_opt(moment.moment_2);
        moment
    });

    record.insert(param_id, AdaptorRecord::from_state(state));
}

// Prunes points based on the given mask.
//
// Args:
//   mask: bool[n]. If True, prune this Gaussian.
async fn prune_points(
    mut splats: Splats<DiffBackend>,
    record: &mut HashMap<ParamId, AdaptorRecord<AdamScaled, DiffBackend>>,
    mut refiner: RefineRecord<MainBackend>,
    prune: Tensor<MainBackend, 1, Bool>,
) -> (Splats<DiffBackend>, RefineRecord<MainBackend>, u32) {
    assert_eq!(
        prune.dims()[0] as u32,
        splats.num_splats(),
        "Prune mask must have same number of elements as splats"
    );

    let prune_count = prune.dims()[0];
    if prune_count == 0 {
        return (splats, refiner, 0);
    }

    let valid_inds = prune.bool_not().argwhere_async().await;

    if valid_inds.dims()[0] == 0 {
        log::warn!("Trying to create empty splat!");
        return (splats, refiner, 0);
    }

    let start_splats = splats.num_splats();
    let new_points = valid_inds.dims()[0] as u32;
    if new_points < start_splats {
        let valid_inds = valid_inds.squeeze(1);
        splats = map_splats_and_opt(
            splats,
            record,
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
        );
        refiner = refiner.keep(valid_inds);
    }
    (splats, refiner, start_splats - new_points)
}
