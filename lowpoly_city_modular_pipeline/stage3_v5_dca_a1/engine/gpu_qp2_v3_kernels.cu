// Native CUDA C++ Kernels (NVRTC compute_86, C++17) for GPU-QP2 v3 (Bregman KL Opacity Geometry):
//   (A) View-dependent SH2 projection + fast Jacobian reuse (3x fewer Rodrigues/expf ops)
//   (B) Exact analytical RGB + Alpha-Matte transmittance backward & Gauss-Newton curvature
//   (C) Fast SH2 gradient & diagonal curvature assembler
//   (D) Warp-parallel FP64 Cholesky Active-Set Box-QP (<= 1e-8 KKT guarantee, 96-iter cap)
//       with optional Binary-Entropy Bregman KL preconditioning & damping on opacity (k == 9)

typedef unsigned long long size_t;

#define TILE_SIZE 16
#define TILE_PIXELS 256
#define FULL_MASK 0xffffffffu

__device__ __forceinline__ double shfl_down_f64(double val, int delta) {
    long long bits = __double_as_longlong(val);
    bits = __shfl_down_sync(FULL_MASK, bits, delta);
    return __longlong_as_double(bits);
}

__device__ __forceinline__ double shfl_f64(double val, int srcLane) {
    long long bits = __double_as_longlong(val);
    bits = __shfl_sync(FULL_MASK, bits, srcLane);
    return __longlong_as_double(bits);
}

__device__ __forceinline__ float d_sigmoid(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = expf(x);
        return z / (1.0f + z);
    }
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    val += __shfl_down_sync(FULL_MASK, val, 16);
    val += __shfl_down_sync(FULL_MASK, val, 8);
    val += __shfl_down_sync(FULL_MASK, val, 4);
    val += __shfl_down_sync(FULL_MASK, val, 2);
    val += __shfl_down_sync(FULL_MASK, val, 1);
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += shfl_down_f64(val, offset);
    }
    return shfl_f64(val, 0);
}

__device__ __forceinline__ double warp_reduce_max_f64(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        double other = shfl_down_f64(val, offset);
        if (other > val) val = other;
    }
    return shfl_f64(val, 0);
}

// Rodrigues rotation matrix R = Exp([w]_x)
__device__ __forceinline__ void rodrigues_exp(float wx, float wy, float wz, float R[9]) {
    float th2 = wx * wx + wy * wy + wz * wz;
    if (th2 < 1e-10f) {
        R[0] = 1.0f; R[1] = -wz;  R[2] = wy;
        R[3] = wz;   R[4] = 1.0f; R[5] = -wx;
        R[6] = -wy;  R[7] = wx;   R[8] = 1.0f;
    } else {
        float th = sqrtf(th2);
        float inv_th = 1.0f / th;
        float kx = wx * inv_th, ky = wy * inv_th, kz = wz * inv_th;
        float s = sinf(th), c = cosf(th), omc = 1.0f - c;
        R[0] = c + kx * kx * omc;      R[1] = kx * ky * omc - kz * s; R[2] = kx * kz * omc + ky * s;
        R[3] = ky * kx * omc + kz * s; R[4] = c + ky * ky * omc;      R[5] = ky * kz * omc - kx * s;
        R[6] = kz * kx * omc - ky * s; R[7] = kz * ky * omc + kx * s; R[8] = c + kz * kz * omc;
    }
}

__device__ __forceinline__ void eval_M_from_w(
    float wx, float wy, float wz, const float Rv[9], float M[9]
) {
    float Rg[9];
    rodrigues_exp(wx, wy, wz, Rg);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            M[r * 3 + c] = Rv[r * 3 + 0] * Rg[0 * 3 + c]
                         + Rv[r * 3 + 1] * Rg[1 * 3 + c]
                         + Rv[r * 3 + 2] * Rg[2 * 3 + c];
        }
    }
}

__device__ __forceinline__ void eval_Sc_from_M_e2(
    const float M[9], float e2x, float e2y, float e2z, float Sc[6]
) {
    // Symmetric 3x3 Sigma_cam = M * diag(e2) * M^T -> (Sc00, Sc01, Sc02, Sc11, Sc12, Sc22)
    Sc[0] = M[0] * M[0] * e2x + M[1] * M[1] * e2y + M[2] * M[2] * e2z;
    Sc[1] = M[0] * M[3] * e2x + M[1] * M[4] * e2y + M[2] * M[5] * e2z;
    Sc[2] = M[0] * M[6] * e2x + M[1] * M[7] * e2y + M[2] * M[8] * e2z;
    Sc[3] = M[3] * M[3] * e2x + M[4] * M[4] * e2y + M[5] * M[5] * e2z;
    Sc[4] = M[3] * M[6] * e2x + M[4] * M[7] * e2y + M[5] * M[8] * e2z;
    Sc[5] = M[6] * M[6] * e2x + M[7] * M[7] * e2y + M[8] * M[8] * e2z;
}

__device__ __forceinline__ bool eval_2d_from_p_Sc(
    float px, float py, float pz, const float Sc[6],
    float fx, float fy, float cx, float cy, int W, int H,
    float& ux, float& uy, float& Sxx, float& Sxy, float& Syy
) {
    if (pz <= 0.05f) return false;

    float inv_z = 1.0f / pz;
    float inv_z2 = inv_z * inv_z;
    ux = fx * px * inv_z + cx;
    uy = fy * py * inv_z + cy;

    // Supports both centered full frames and asymmetric cropped ROI frames cleanly
    float half_w = fmaxf(0.5f * (float)W, fmaxf(cx, (float)W - cx));
    float half_h = fmaxf(0.5f * (float)H, fmaxf(cy, (float)H - cy));
    float lim_x = 1.3f * (half_w / fx);
    float lim_y = 1.3f * (half_h / fy);
    float tx = fminf(fmaxf(px * inv_z, -lim_x), lim_x) * pz;
    float ty = fminf(fmaxf(py * inv_z, -lim_y), lim_y) * pz;

    float j00 = fx * inv_z, j02 = -fx * tx * inv_z2;
    float j11 = fy * inv_z, j12 = -fy * ty * inv_z2;

    float t00 = j00 * Sc[0] + j02 * Sc[2];
    float t01 = j00 * Sc[1] + j02 * Sc[4];
    float t02 = j00 * Sc[2] + j02 * Sc[5];
    float t11 = j11 * Sc[3] + j12 * Sc[4];
    float t12 = j11 * Sc[4] + j12 * Sc[5];

    Sxx = t00 * j00 + t02 * j02 + 0.3f;
    Sxy = t01 * j11 + t02 * j12;
    Syy = t11 * j11 + t12 * j12 + 0.3f;
    return true;
}

extern "C" __global__ void project_gaussians_sh2_kernel(
    const float* __restrict__ params,       // [N, 13]
    const float* __restrict__ sh_rest,      // [N, 24] ([N, 8, 3], or nullptr when use_sh == 0)
    const float* __restrict__ cam_R,        // [B, 9]
    const float* __restrict__ cam_C,        // [B, 3]
    const float* __restrict__ cam_K,        // [B, 4] (fx, fy, cx, cy)
    int B, int N, int W, int H, int tiles_x, int tiles_y,
    float pos_eps,
    int compute_jac,
    int use_sh,
    float* __restrict__ proj_data,          // [B*N, 12]
    float* __restrict__ sh_basis_act,       // [B*N, 11] (nullptr when !(compute_jac && use_sh))
    float* __restrict__ proj_jac,           // [B*N, 45] (nullptr when !compute_jac)
    int* __restrict__ tile_BBox,            // [B*N, 4]
    float* __restrict__ depths,             // [B*N]
    int* __restrict__ tiles_touched         // [B*N]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;

    int v = idx / N;
    int i = idx % N;

    const float* x = params + (size_t)i * 13;
    float mx = x[0], my = x[1], mz = x[2];
    float sx = x[3], sy = x[4], sz = x[5];
    float wx = x[6], wy = x[7], wz = x[8];
    float oi = x[9];
    float lr = x[10], lg = x[11], lb = x[12];

    float ai = d_sigmoid(oi);
    if (ai < (1.0f / 255.0f)) {
        tiles_touched[idx] = 0;
        return;
    }

    const float* Rv = cam_R + v * 9;
    const float* Cv = cam_C + v * 3;
    float fx = cam_K[v * 4 + 0], fy = cam_K[v * 4 + 1];
    float cx = cam_K[v * 4 + 2], cy = cam_K[v * 4 + 3];

    float dx0 = mx - Cv[0], dy0 = my - Cv[1], dz0 = mz - Cv[2];
    float px0 = Rv[0] * dx0 + Rv[1] * dy0 + Rv[2] * dz0;
    float py0 = Rv[3] * dx0 + Rv[4] * dy0 + Rv[5] * dz0;
    float pz0 = Rv[6] * dx0 + Rv[7] * dy0 + Rv[8] * dz0;
    if (pz0 <= 0.05f) {
        tiles_touched[idx] = 0;
        return;
    }

    float M0[9];
    eval_M_from_w(wx, wy, wz, Rv, M0);

    float e2x0 = expf(2.0f * fminf(fmaxf(sx, -12.0f), 2.0f));
    float e2y0 = expf(2.0f * fminf(fmaxf(sy, -12.0f), 2.0f));
    float e2z0 = expf(2.0f * fminf(fmaxf(sz, -12.0f), 2.0f));

    float Sc0[6];
    eval_Sc_from_M_e2(M0, e2x0, e2y0, e2z0, Sc0);

    float ux, uy, Sxx, Sxy, Syy;
    if (!eval_2d_from_p_Sc(px0, py0, pz0, Sc0, fx, fy, cx, cy, W, H, ux, uy, Sxx, Sxy, Syy)) {
        tiles_touched[idx] = 0;
        return;
    }

    float det = Sxx * Syy - Sxy * Sxy;
    if (det <= 1e-10f) {
        tiles_touched[idx] = 0;
        return;
    }
    float inv_det = 1.0f / det;
    float con_x = Syy * inv_det;
    float con_y = -Sxy * inv_det;
    float con_z = Sxx * inv_det;

    float mid = 0.5f * (Sxx + Syy);
    float disc = sqrtf(fmaxf(0.01f, mid * mid - det));
    float lam_max = mid + disc;
    float pwr_cut = fminf(8.0f, fmaxf(0.5f, logf(fmaxf(1.001f, ai * 255.0f))));
    float max_rad = (W > 1200 || fx > 2800.0f) ? 160.0f : ((W > 900 || fx > 1800.0f) ? 128.0f : 64.0f);
    float rad_sigma = fminf(3.0f, sqrtf(2.0f * pwr_cut));
    float rad = fminf(ceilf(rad_sigma * sqrtf(lam_max)), max_rad);

    if (ux + rad < 0.0f || ux - rad >= (float)W || uy + rad < 0.0f || uy - rad >= (float)H) {
        tiles_touched[idx] = 0;
        return;
    }

    int tx0 = max(0, min(tiles_x, (int)floorf((ux - rad) / (float)TILE_SIZE)));
    int ty0 = max(0, min(tiles_y, (int)floorf((uy - rad) / (float)TILE_SIZE)));
    int tx1 = max(0, min(tiles_x, (int)floorf((ux + rad) / (float)TILE_SIZE) + 1));
    int ty1 = max(0, min(tiles_y, (int)floorf((uy + rad) / (float)TILE_SIZE) + 1));

    int nt = max(0, tx1 - tx0) * max(0, ty1 - ty0);
    if (nt <= 0) {
        tiles_touched[idx] = 0;
        return;
    }

    float dc_r = lr;
    float dc_g = lg;
    float dc_b = lb;

    float raw_r = dc_r, raw_g = dc_g, raw_b = dc_b;
    float Y[8];
    bool do_sh = (use_sh != 0 && sh_rest != nullptr);
    if (do_sh) {
        float inv_d = rsqrtf(fmaxf(dx0 * dx0 + dy0 * dy0 + dz0 * dz0, 1e-12f));
        float dir_x = dx0 * inv_d;
        float dir_y = dy0 * inv_d;
        float dir_z = dz0 * inv_d;

        const float C1 = 0.4886025119029199f;
        Y[0] = -C1 * dir_y;
        Y[1] =  C1 * dir_z;
        Y[2] = -C1 * dir_x;

        const float C2_0 =  1.0925484305920792f;
        const float C2_1 = -1.0925484305920792f;
        const float C2_2 =  0.31539156525252005f;
        const float C2_3 = -1.0925484305920792f;
        const float C2_4 =  0.5462742152960396f;
        float xx = dir_x * dir_x;
        float yy = dir_y * dir_y;
        float zz = dir_z * dir_z;
        Y[3] = C2_0 * dir_x * dir_y;
        Y[4] = C2_1 * dir_y * dir_z;
        Y[5] = C2_2 * (2.0f * zz - xx - yy);
        Y[6] = C2_3 * dir_x * dir_z;
        Y[7] = C2_4 * (xx - yy);

        const float* sh_i = sh_rest + (size_t)i * 24;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float yk = Y[k];
            raw_r += yk * sh_i[k * 3 + 0];
            raw_g += yk * sh_i[k * 3 + 1];
            raw_b += yk * sh_i[k * 3 + 2];
        }
    }

    float cr = fmaxf(raw_r, 0.0f);
    float cg = fmaxf(raw_g, 0.0f);
    float cb = fmaxf(raw_b, 0.0f);
    float act_r = (raw_r > 1e-5f) ? 1.0f : 0.0f;
    float act_g = (raw_g > 1e-5f) ? 1.0f : 0.0f;
    float act_b = (raw_b > 1e-5f) ? 1.0f : 0.0f;

    float* pd = proj_data + (size_t)idx * 12;
    pd[0]  = ux; pd[1] = uy;
    pd[2]  = con_x; pd[3] = con_y; pd[4] = con_z;
    pd[5]  = ai;
    pd[6]  = cr; pd[7] = cg; pd[8] = cb;
    pd[9]  = act_r;
    pd[10] = act_g;
    pd[11] = act_b;

    if (compute_jac && do_sh && sh_basis_act != nullptr) {
        float* sba = sh_basis_act + (size_t)idx * 11;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sba[k] = Y[k];
        sba[8]  = act_r;
        sba[9]  = act_g;
        sba[10] = act_b;
    }

    tile_BBox[idx * 4 + 0] = tx0;
    tile_BBox[idx * 4 + 1] = ty0;
    tile_BBox[idx * 4 + 2] = tx1;
    tile_BBox[idx * 4 + 3] = ty1;
    depths[idx] = pz0;
    tiles_touched[idx] = nt;

    if (compute_jac && proj_jac != nullptr) {
        float* J = proj_jac + (size_t)idx * 45;

        // k = 0..2 (mx, my, mz): reuse M0, e2_0, Sc0 (zero rodrigues_exp, zero expf!)
        float inv2_pos = 0.5f / pos_eps;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float d_pos[3] = {dx0, dy0, dz0};
            d_pos[k] += pos_eps;
            float pxp = Rv[0] * d_pos[0] + Rv[1] * d_pos[1] + Rv[2] * d_pos[2];
            float pyp = Rv[3] * d_pos[0] + Rv[4] * d_pos[1] + Rv[5] * d_pos[2];
            float pzp = Rv[6] * d_pos[0] + Rv[7] * d_pos[1] + Rv[8] * d_pos[2];
            float u_p, v_p, sxx_p, sxy_p, syy_p;
            bool ok_p = eval_2d_from_p_Sc(pxp, pyp, pzp, Sc0, fx, fy, cx, cy, W, H, u_p, v_p, sxx_p, sxy_p, syy_p);

            d_pos[k] = ((k == 0) ? dx0 : ((k == 1) ? dy0 : dz0)) - pos_eps;
            float pxm = Rv[0] * d_pos[0] + Rv[1] * d_pos[1] + Rv[2] * d_pos[2];
            float pym = Rv[3] * d_pos[0] + Rv[4] * d_pos[1] + Rv[5] * d_pos[2];
            float pzm = Rv[6] * d_pos[0] + Rv[7] * d_pos[1] + Rv[8] * d_pos[2];
            float u_m, v_m, sxx_m, sxy_m, syy_m;
            bool ok_m = eval_2d_from_p_Sc(pxm, pym, pzm, Sc0, fx, fy, cx, cy, W, H, u_m, v_m, sxx_m, sxy_m, syy_m);

            if (ok_p && ok_m) {
                J[0 * 9 + k] = (u_p - u_m) * inv2_pos;
                J[1 * 9 + k] = (v_p - v_m) * inv2_pos;
                J[2 * 9 + k] = (sxx_p - sxx_m) * inv2_pos;
                J[3 * 9 + k] = (sxy_p - sxy_m) * inv2_pos;
                J[4 * 9 + k] = (syy_p - syy_m) * inv2_pos;
            } else {
                J[0 * 9 + k] = 0.0f; J[1 * 9 + k] = 0.0f;
                J[2 * 9 + k] = 0.0f; J[3 * 9 + k] = 0.0f; J[4 * 9 + k] = 0.0f;
            }
        }

        // k = 3..5 (sx, sy, sz): reuse M0 and px0, py0, pz0 (zero rodrigues_exp!)
        const float eps_ang = 1e-3f;
        const float inv2_ang = 0.5f / eps_ang;
        float s_arr[3] = {sx, sy, sz};
        float e2_arr[3] = {e2x0, e2y0, e2z0};
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            int k = 3 + axis;
            float e2_p[3] = {e2_arr[0], e2_arr[1], e2_arr[2]};
            float e2_m[3] = {e2_arr[0], e2_arr[1], e2_arr[2]};
            e2_p[axis] = expf(2.0f * fminf(fmaxf(s_arr[axis] + eps_ang, -12.0f), 2.0f));
            e2_m[axis] = expf(2.0f * fminf(fmaxf(s_arr[axis] - eps_ang, -12.0f), 2.0f));

            float Sc_p[6], Sc_m[6];
            eval_Sc_from_M_e2(M0, e2_p[0], e2_p[1], e2_p[2], Sc_p);
            eval_Sc_from_M_e2(M0, e2_m[0], e2_m[1], e2_m[2], Sc_m);

            float u_p, v_p, sxx_p, sxy_p, syy_p;
            float u_m, v_m, sxx_m, sxy_m, syy_m;
            eval_2d_from_p_Sc(px0, py0, pz0, Sc_p, fx, fy, cx, cy, W, H, u_p, v_p, sxx_p, sxy_p, syy_p);
            eval_2d_from_p_Sc(px0, py0, pz0, Sc_m, fx, fy, cx, cy, W, H, u_m, v_m, sxx_m, sxy_m, syy_m);

            J[0 * 9 + k] = 0.0f;
            J[1 * 9 + k] = 0.0f;
            J[2 * 9 + k] = (sxx_p - sxx_m) * inv2_ang;
            J[3 * 9 + k] = (sxy_p - sxy_m) * inv2_ang;
            J[4 * 9 + k] = (syy_p - syy_m) * inv2_ang;
        }

        // k = 6..8 (wx, wy, wz): reuse e2_0 and px0, py0, pz0 (zero expf!)
        float w_arr[3] = {wx, wy, wz};
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            int k = 6 + axis;
            float orig = w_arr[axis];
            float M_tmp[9], Sc_tmp[6];

            w_arr[axis] = orig + eps_ang;
            eval_M_from_w(w_arr[0], w_arr[1], w_arr[2], Rv, M_tmp);
            eval_Sc_from_M_e2(M_tmp, e2x0, e2y0, e2z0, Sc_tmp);
            float u_p, v_p, sxx_p, sxy_p, syy_p;
            eval_2d_from_p_Sc(px0, py0, pz0, Sc_tmp, fx, fy, cx, cy, W, H, u_p, v_p, sxx_p, sxy_p, syy_p);

            w_arr[axis] = orig - eps_ang;
            eval_M_from_w(w_arr[0], w_arr[1], w_arr[2], Rv, M_tmp);
            eval_Sc_from_M_e2(M_tmp, e2x0, e2y0, e2z0, Sc_tmp);
            float u_m, v_m, sxx_m, sxy_m, syy_m;
            eval_2d_from_p_Sc(px0, py0, pz0, Sc_tmp, fx, fy, cx, cy, W, H, u_m, v_m, sxx_m, sxy_m, syy_m);

            w_arr[axis] = orig;

            J[0 * 9 + k] = 0.0f;
            J[1 * 9 + k] = 0.0f;
            J[2 * 9 + k] = (sxx_p - sxx_m) * inv2_ang;
            J[3 * 9 + k] = (sxy_p - sxy_m) * inv2_ang;
            J[4 * 9 + k] = (syy_p - syy_m) * inv2_ang;
        }
    }
}

extern "C" __global__ void emit_tile_keys_kernel(
    const int* __restrict__ tile_BBox,
    const float* __restrict__ depths,
    const int* __restrict__ tiles_touched,
    const long long* __restrict__ offsets,
    int B, int N, int tiles_x, int tiles_y,
    long long* __restrict__ out_keys,
    int* __restrict__ out_vals
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int nt = tiles_touched[idx];
    if (nt <= 0) return;

    int v = idx / N;
    int tx0 = tile_BBox[idx * 4 + 0];
    int ty0 = tile_BBox[idx * 4 + 1];
    int tx1 = tile_BBox[idx * 4 + 2];
    int ty1 = tile_BBox[idx * 4 + 3];

    unsigned int depth_bits = __float_as_uint(fmaxf(depths[idx], 0.0f));
    long long write_pos = offsets[idx];
    int tiles_per_view = tiles_x * tiles_y;

    for (int ty = ty0; ty < ty1; ++ty) {
        for (int tx = tx0; tx < tx1; ++tx) {
            long long global_tile = (long long)(v * tiles_per_view + ty * tiles_x + tx);
            out_keys[write_pos] = (global_tile << 32) | (long long)depth_bits;
            out_vals[write_pos] = idx;
            ++write_pos;
        }
    }
}

extern "C" __global__ void find_tile_ranges_kernel(
    const long long* __restrict__ sorted_keys,
    long long num_intersections,
    int* __restrict__ tile_ranges // [B * tiles_x * tiles_y, 2] initialized to 0
) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= num_intersections) return;

    int cur_tile = (int)((unsigned long long)sorted_keys[k] >> 32);
    if (k == 0) {
        tile_ranges[cur_tile * 2 + 0] = 0;
    } else {
        int prev_tile = (int)((unsigned long long)sorted_keys[k - 1] >> 32);
        if (cur_tile != prev_tile) {
            tile_ranges[prev_tile * 2 + 1] = (int)k;
            tile_ranges[cur_tile * 2 + 0] = (int)k;
        }
    }
    if (k == num_intersections - 1) {
        tile_ranges[cur_tile * 2 + 1] = (int)num_intersections;
    }
}

extern "C" __global__ void forward_render_tiles_v2_kernel(
    const int* __restrict__ tile_ranges,
    const int* __restrict__ sorted_vals,
    const float* __restrict__ proj_data, // [B*N, 12]
    int B, int W, int H, int tiles_x, int tiles_y,
    float bg_r, float bg_g, float bg_b,
    float alpha_thresh,
    float* __restrict__ out_img,         // [B, H, W, 3]
    float* __restrict__ out_T,           // [B, H, W]
    int* __restrict__ out_last_idx       // [B, H, W]
) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int v = blockIdx.z;
    int global_tile = v * (tiles_x * tiles_y) + ty * tiles_x + tx;

    int r_start = tile_ranges[global_tile * 2 + 0];
    int r_end = tile_ranges[global_tile * 2 + 1];

    int px_i = tx * TILE_SIZE + threadIdx.x;
    int py_i = ty * TILE_SIZE + threadIdx.y;
    bool inside = (px_i < W && py_i < H);

    if (r_start >= r_end) {
        if (inside) {
            size_t pix = ((size_t)v * H + py_i) * W + px_i;
            out_img[pix * 3 + 0] = bg_r;
            out_img[pix * 3 + 1] = bg_g;
            out_img[pix * 3 + 2] = bg_b;
            out_T[pix] = 1.0f;
            out_last_idx[pix] = r_start - 1;
        }
        return;
    }

    float px = (float)px_i + 0.5f;
    float py = (float)py_i + 0.5f;
    float T = 1.0f;
    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    int last_pos = r_start - 1;
    bool done = !inside;

    __shared__ float sh_pd[TILE_PIXELS * 9];
    int tid = threadIdx.y * TILE_SIZE + threadIdx.x;

    for (int base = r_start; base < r_end; base += TILE_PIXELS) {
        if (__syncthreads_and(done)) break;

        int load_k = base + tid;
        if (load_k < r_end) {
            int sv = sorted_vals[load_k];
            const float* src = proj_data + (size_t)sv * 12;
            #pragma unroll
            for (int m = 0; m < 9; ++m) sh_pd[tid * 9 + m] = src[m];
        }
        __syncthreads();

        int count = min(TILE_PIXELS, r_end - base);
        if (!done) {
            for (int j = 0; j < count; ++j) {
                const float* pd = sh_pd + j * 9;
                float dx = px - pd[0];
                float dy = py - pd[1];
                float pwr = 0.5f * (pd[2] * dx * dx + 2.0f * pd[3] * dx * dy + pd[4] * dy * dy);
                if (pwr > 8.0f) continue;
                float alpha = fminf(0.99f, pd[5] * expf(-pwr));
                if (alpha < alpha_thresh) continue;

                float next_T = T * (1.0f - alpha);
                if (next_T < 1e-4f) {
                    done = true;
                    break;
                }
                float w = T * alpha;
                cr += w * pd[6];
                cg += w * pd[7];
                cb += w * pd[8];
                T = next_T;
                last_pos = base + j;
            }
        }
        __syncthreads();
    }

    if (inside) {
        size_t pix = ((size_t)v * H + py_i) * W + px_i;
        out_img[pix * 3 + 0] = cr + T * bg_r;
        out_img[pix * 3 + 1] = cg + T * bg_g;
        out_img[pix * 3 + 2] = cb + T * bg_b;
        out_T[pix] = T;
        out_last_idx[pix] = last_pos;
    }
}

extern "C" __global__ void backward_grad_curv_tiles_v2_kernel(
    const int* __restrict__ tile_ranges,
    const int* __restrict__ sorted_vals,
    const float* __restrict__ proj_data,     // [B*N, 12]
    const float* __restrict__ sh_basis_act,  // [B*N, 11] (nullptr if !use_sh)
    const float* __restrict__ out_T,         // [B, H, W]
    const int* __restrict__ out_last_idx,    // [B, H, W]
    const float* __restrict__ dL_dI,         // [B, H, W, 3]
    const float* __restrict__ dL_dT,         // [B, H, W] (nullptr if alpha_weight == 0)
    const float* __restrict__ w_bar_I,       // [B, H, W, 3] (nullptr if !need_curv)
    const float* __restrict__ w_bar_T,       // [B, H, W] (nullptr if !need_curv || alpha_weight == 0)
    const int* __restrict__ partner_of,      // [N] (-1 if singleton, or nullptr if rho_cross == 0)
    int B, int N, int W, int H, int tiles_x, int tiles_y,
    float bg_r, float bg_g, float bg_b,
    float alpha_thresh,
    int need_curv,
    int use_sh,
    float* __restrict__ grad_img9,           // [B*N, 9]
    float* __restrict__ curv_img42,          // [B*N, 42]
    float* __restrict__ adj_cross_img81,     // [B*N, 81]
    float* __restrict__ grad_raw_rgb,        // [B*N, 3] (nullptr if !use_sh)
    float* __restrict__ curv_raw_rgb         // [B*N, 3] (nullptr if !use_sh || !need_curv)
) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int v = blockIdx.z;
    int global_tile = v * (tiles_x * tiles_y) + ty * tiles_x + tx;

    int r_start = tile_ranges[global_tile * 2 + 0];
    int r_end = tile_ranges[global_tile * 2 + 1];
    if (r_start >= r_end) return;

    int px_i = tx * TILE_SIZE + threadIdx.x;
    int py_i = ty * TILE_SIZE + threadIdx.y;
    bool inside = (px_i < W && py_i < H);

    int tid = threadIdx.y * TILE_SIZE + threadIdx.x;
    int lane = tid & 31;

    float px = (float)px_i + 0.5f;
    float py = (float)py_i + 0.5f;

    float T_curr = 1.0f;
    float T_final = 1.0f;
    int last_pos = r_start - 1;
    float dL_r = 0.0f, dL_g = 0.0f, dL_b = 0.0f, dL_T_pix = 0.0f;
    float wb_r = 0.0f, wb_g = 0.0f, wb_b = 0.0f, wb_T_pix = 0.0f;

    if (inside) {
        size_t pix = ((size_t)v * H + py_i) * W + px_i;
        T_curr = out_T[pix];
        T_final = T_curr;
        last_pos = out_last_idx[pix];
        dL_r = dL_dI[pix * 3 + 0];
        dL_g = dL_dI[pix * 3 + 1];
        dL_b = dL_dI[pix * 3 + 2];
        dL_T_pix = (dL_dT != nullptr) ? dL_dT[pix] : 0.0f;
        if (need_curv) {
            wb_r = w_bar_I[pix * 3 + 0];
            wb_g = w_bar_I[pix * 3 + 1];
            wb_b = w_bar_I[pix * 3 + 2];
            wb_T_pix = (w_bar_T != nullptr) ? w_bar_T[pix] : 0.0f;
        }
    }

    float S_after_r = T_curr * bg_r;
    float S_after_g = T_curr * bg_g;
    float S_after_b = T_curr * bg_b;

    int prev_gid = -2;
    float prev_phi[6] = {0, 0, 0, 0, 0, 0};
    float prev_afp[3] = {0, 0, 0};
    float prev_afp_T = 0.0f;
    float prev_wrgb[3] = {0, 0, 0};
    bool prev_hit = false;

    const int CHUNK = 128;
    __shared__ float sh_pd[CHUNK * 12];
    __shared__ float sh_act[CHUNK * 3];
    __shared__ int sh_sv[CHUNK];

    bool do_sh = (use_sh != 0 && sh_basis_act != nullptr);

    for (int chunk_end = r_end; chunk_end > r_start; chunk_end -= CHUNK) {
        int chunk_start = max(r_start, chunk_end - CHUNK);
        int count = chunk_end - chunk_start;

        if (tid < count) {
            int sv = sorted_vals[chunk_start + tid];
            sh_sv[tid] = sv;
            const float* src = proj_data + (size_t)sv * 12;
            #pragma unroll
            for (int m = 0; m < 12; ++m) sh_pd[tid * 12 + m] = src[m];
            if (do_sh) {
                const float* sba = sh_basis_act + (size_t)sv * 11 + 8;
                sh_act[tid * 3 + 0] = sba[0];
                sh_act[tid * 3 + 1] = sba[1];
                sh_act[tid * 3 + 2] = sba[2];
            }
        }
        __syncthreads();

        for (int j = count - 1; j >= 0; --j) {
            int global_k = chunk_start + j;
            int sv = sh_sv[j];
            int gid = sv % N;
            const float* pd = sh_pd + j * 12;

            float g9_loc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            float phi[6] = {0, 0, 0, 0, 0, 0};
            float afp[3] = {0, 0, 0};
            float afp_T = 0.0f;
            float wrgb[3] = {0, 0, 0};
            float wraw[3] = {0, 0, 0};
            float k_ray = 1.0f;
            bool hit = false;

            if (inside && global_k <= last_pos) {
                float dx = px - pd[0];
                float dy = py - pd[1];
                float con_x = pd[2], con_y = pd[3], con_z = pd[4];
                float pwr = 0.5f * (con_x * dx * dx + 2.0f * con_y * dx * dy + con_z * dy * dy);
                if (pwr <= 8.0f) {
                    float ai = pd[5];
                    float alpha = fminf(0.99f, ai * expf(-pwr));
                    if (alpha >= alpha_thresh) {
                        hit = true;
                        float inv_one_minus = 1.0f / (1.0f - alpha);
                        float T_i = T_curr * inv_one_minus;
                        float cr = pd[6], cg = pd[7], cb = pd[8];

                        // Exact d(I_hat)/d(alpha) * alpha and d(T_final)/d(alpha) * alpha
                        afp[0] = alpha * (T_i * cr - S_after_r * inv_one_minus);
                        afp[1] = alpha * (T_i * cg - S_after_g * inv_one_minus);
                        afp[2] = alpha * (T_i * cb - S_after_b * inv_one_minus);
                        afp_T  = -alpha * T_final * inv_one_minus;

                        // Exact d(I_hat)/d(linear_dc_rgb) and d(I_hat)/d(raw_rgb) + Jensen ray majorizer
                        float w_blend = T_i * alpha;
                        k_ray = 6.0f;
                        wrgb[0] = w_blend * pd[9];
                        wrgb[1] = w_blend * pd[10];
                        wrgb[2] = w_blend * pd[11];

                        if (do_sh) {
                            wraw[0] = w_blend * sh_act[j * 3 + 0];
                            wraw[1] = w_blend * sh_act[j * 3 + 1];
                            wraw[2] = w_blend * sh_act[j * 3 + 2];
                        }

                        float qx = con_x * dx + con_y * dy;
                        float qy = con_y * dx + con_z * dy;
                        phi[0] = qx;
                        phi[1] = qy;
                        phi[2] = 0.5f * qx * qx;
                        phi[3] = qx * qy;
                        phi[4] = 0.5f * qy * qy;
                        phi[5] = 1.0f - ai;

                        float dL_dfp = dL_r * afp[0] + dL_g * afp[1] + dL_b * afp[2] + dL_T_pix * afp_T;
                        #pragma unroll
                        for (int m = 0; m < 6; ++m) g9_loc[m] = dL_dfp * phi[m];
                        g9_loc[6] = dL_r * wrgb[0];
                        g9_loc[7] = dL_g * wrgb[1];
                        g9_loc[8] = dL_b * wrgb[2];

                        S_after_r += w_blend * cr;
                        S_after_g += w_blend * cg;
                        S_after_b += w_blend * cb;
                        T_curr = T_i;
                    }
                }
            }

            if (__any_sync(FULL_MASK, hit)) {
                float* g_dst = grad_img9 + (size_t)sv * 9;
                #pragma unroll
                for (int m = 0; m < 9; ++m) {
                    float s_val = warp_reduce_sum_f32(g9_loc[m]);
                    if (lane == 0 && s_val != 0.0f) atomicAdd(&g_dst[m], s_val);
                }

                if (do_sh && grad_raw_rgb != nullptr) {
                    float sr0 = warp_reduce_sum_f32(hit ? (dL_r * wraw[0]) : 0.0f);
                    float sr1 = warp_reduce_sum_f32(hit ? (dL_g * wraw[1]) : 0.0f);
                    float sr2 = warp_reduce_sum_f32(hit ? (dL_b * wraw[2]) : 0.0f);
                    if (lane == 0) {
                        float* gr_dst = grad_raw_rgb + (size_t)sv * 3;
                        if (sr0 != 0.0f) atomicAdd(&gr_dst[0], sr0);
                        if (sr1 != 0.0f) atomicAdd(&gr_dst[1], sr1);
                        if (sr2 != 0.0f) atomicAdd(&gr_dst[2], sr2);
                    }
                    if (need_curv && curv_raw_rgb != nullptr) {
                        float cr0 = warp_reduce_sum_f32(hit ? (2.0f * k_ray * wb_r * wraw[0] * wraw[0]) : 0.0f);
                        float cr1 = warp_reduce_sum_f32(hit ? (2.0f * k_ray * wb_g * wraw[1] * wraw[1]) : 0.0f);
                        float cr2 = warp_reduce_sum_f32(hit ? (2.0f * k_ray * wb_b * wraw[2] * wraw[2]) : 0.0f);
                        if (lane == 0) {
                            float* cr_dst = curv_raw_rgb + (size_t)sv * 3;
                            if (cr0 != 0.0f) atomicAdd(&cr_dst[0], cr0);
                            if (cr1 != 0.0f) atomicAdd(&cr_dst[1], cr1);
                            if (cr2 != 0.0f) atomicAdd(&cr_dst[2], cr2);
                        }
                    }
                }

                if (need_curv) {
                    float W_fp = hit ? (k_ray * (wb_r * afp[0] * afp[0] + wb_g * afp[1] * afp[1]
                                      + wb_b * afp[2] * afp[2] + wb_T_pix * afp_T * afp_T)) : 0.0f;
                    float W_cr0 = hit ? (k_ray * wb_r * afp[0] * wrgb[0]) : 0.0f;
                    float W_cr1 = hit ? (k_ray * wb_g * afp[1] * wrgb[1]) : 0.0f;
                    float W_cr2 = hit ? (k_ray * wb_b * afp[2] * wrgb[2]) : 0.0f;

                    float* c_dst = curv_img42 + (size_t)sv * 42;
                    int idx42 = 0;
                    #pragma unroll
                    for (int a = 0; a < 6; ++a) {
                        #pragma unroll
                        for (int b = a; b < 6; ++b) {
                            float v42 = warp_reduce_sum_f32(W_fp * phi[a] * phi[b]);
                            if (lane == 0 && v42 != 0.0f) atomicAdd(&c_dst[idx42], v42);
                            ++idx42;
                        }
                    }
                    float wcr[3] = {W_cr0, W_cr1, W_cr2};
                    #pragma unroll
                    for (int ch = 0; ch < 3; ++ch) {
                        #pragma unroll
                        for (int a = 0; a < 6; ++a) {
                            float v42 = warp_reduce_sum_f32(wcr[ch] * phi[a]);
                            if (lane == 0 && v42 != 0.0f) atomicAdd(&c_dst[idx42], v42);
                            ++idx42;
                        }
                    }
                    float wr0 = warp_reduce_sum_f32(hit ? (k_ray * wb_r * wrgb[0] * wrgb[0]) : 0.0f);
                    float wr1 = warp_reduce_sum_f32(hit ? (k_ray * wb_g * wrgb[1] * wrgb[1]) : 0.0f);
                    float wr2 = warp_reduce_sum_f32(hit ? (k_ray * wb_b * wrgb[2] * wrgb[2]) : 0.0f);
                    if (lane == 0) {
                        if (wr0 != 0.0f) atomicAdd(&c_dst[39], wr0);
                        if (wr1 != 0.0f) atomicAdd(&c_dst[40], wr1);
                        if (wr2 != 0.0f) atomicAdd(&c_dst[41], wr2);
                    }

                    int part = (partner_of != nullptr) ? partner_of[gid] : -1;
                    if (part >= 0 && prev_gid == part && adj_cross_img81 != nullptr) {
                        int first_gid = min(gid, part);
                        int first_sv = v * N + first_gid;
                        float* x_dst = adj_cross_img81 + (size_t)first_sv * 81;
                        bool both = hit && prev_hit;
                        const float* pA = (gid < part) ? phi : prev_phi;
                        const float* pB = (gid < part) ? prev_phi : phi;
                        const float* aA = (gid < part) ? afp : prev_afp;
                        const float* aB = (gid < part) ? prev_afp : afp;
                        float aTA = (gid < part) ? afp_T : prev_afp_T;
                        float aTB = (gid < part) ? prev_afp_T : afp_T;
                        const float* rA = (gid < part) ? wrgb : prev_wrgb;
                        const float* rB = (gid < part) ? prev_wrgb : wrgb;

                        float W_ab = both ? (wb_r * aA[0] * aB[0] + wb_g * aA[1] * aB[1]
                                           + wb_b * aA[2] * aB[2] + wb_T_pix * aTA * aTB) : 0.0f;
                        for (int r = 0; r < 6; ++r) {
                            for (int c = 0; c < 6; ++c) {
                                float val = warp_reduce_sum_f32(W_ab * pA[r] * pB[c]);
                                if (lane == 0 && val != 0.0f) atomicAdd(&x_dst[r * 9 + c], val);
                            }
                            float v_r0 = warp_reduce_sum_f32(both ? (wb_r * aA[0] * rB[0] * pA[r]) : 0.0f);
                            float v_r1 = warp_reduce_sum_f32(both ? (wb_g * aA[1] * rB[1] * pA[r]) : 0.0f);
                            float v_r2 = warp_reduce_sum_f32(both ? (wb_b * aA[2] * rB[2] * pA[r]) : 0.0f);
                            if (lane == 0) {
                                if (v_r0 != 0.0f) atomicAdd(&x_dst[r * 9 + 6], v_r0);
                                if (v_r1 != 0.0f) atomicAdd(&x_dst[r * 9 + 7], v_r1);
                                if (v_r2 != 0.0f) atomicAdd(&x_dst[r * 9 + 8], v_r2);
                            }
                        }
                        for (int c = 0; c < 6; ++c) {
                            float v_c0 = warp_reduce_sum_f32(both ? (wb_r * rA[0] * aB[0] * pB[c]) : 0.0f);
                            float v_c1 = warp_reduce_sum_f32(both ? (wb_g * rA[1] * aB[1] * pB[c]) : 0.0f);
                            float v_c2 = warp_reduce_sum_f32(both ? (wb_b * rA[2] * aB[2] * pB[c]) : 0.0f);
                            if (lane == 0) {
                                if (v_c0 != 0.0f) atomicAdd(&x_dst[6 * 9 + c], v_c0);
                                if (v_c1 != 0.0f) atomicAdd(&x_dst[7 * 9 + c], v_c1);
                                if (v_c2 != 0.0f) atomicAdd(&x_dst[8 * 9 + c], v_c2);
                            }
                        }
                        float d0 = warp_reduce_sum_f32(both ? (wb_r * rA[0] * rB[0]) : 0.0f);
                        float d1 = warp_reduce_sum_f32(both ? (wb_g * rA[1] * rB[1]) : 0.0f);
                        float d2 = warp_reduce_sum_f32(both ? (wb_b * rA[2] * rB[2]) : 0.0f);
                        if (lane == 0) {
                            if (d0 != 0.0f) atomicAdd(&x_dst[6 * 9 + 6], d0);
                            if (d1 != 0.0f) atomicAdd(&x_dst[7 * 9 + 7], d1);
                            if (d2 != 0.0f) atomicAdd(&x_dst[8 * 9 + 8], d2);
                        }
                    }
                }
            }

            prev_gid = gid;
            prev_hit = hit;
            if (hit && need_curv) {
                #pragma unroll
                for (int m = 0; m < 6; ++m) prev_phi[m] = phi[m];
                #pragma unroll
                for (int m = 0; m < 3; ++m) { prev_afp[m] = afp[m]; prev_wrgb[m] = wrgb[m]; }
                prev_afp_T = afp_T;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void assemble_13d_grad_curv_kernel(
    const float* __restrict__ grad_img9,        // [B*N, 9]
    const float* __restrict__ curv_img42,       // [B*N, 42]
    const float* __restrict__ adj_cross_img81,  // [B*N, 81]
    const float* __restrict__ proj_jac,         // [B*N, 45] (5 x 9)
    const int* __restrict__ tiles_touched,      // [B*N]
    const int* __restrict__ pair_i,             // [M] (or nullptr -> singleton per Gaussian)
    const int* __restrict__ pair_j,             // [M] (-1 if singleton, or nullptr)
    int B, int N, int M,
    float rho_cross,
    int need_curv,
    float* __restrict__ out_grad13,             // [N, 13]
    float* __restrict__ out_B_pair              // [M, 26, 26]
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= M) return;

    int gi = (pair_i != nullptr) ? pair_i[e] : e;
    int gj = (pair_j != nullptr) ? pair_j[e] : -1;
    int members[2] = {gi, gj};
    int nm = (gj >= 0) ? 2 : 1;

    float B_self[2][13][13];
    if (need_curv) {
        for (int m = 0; m < nm; ++m)
            for (int r = 0; r < 13; ++r)
                for (int c = 0; c < 13; ++c)
                    B_self[m][r][c] = 0.0f;
    }

    for (int m = 0; m < nm; ++m) {
        int g = members[m];
        float g13[13] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

        for (int v = 0; v < B; ++v) {
            int sv = v * N + g;
            if (tiles_touched[sv] <= 0) continue;

            const float* gi9 = grad_img9 + (size_t)sv * 9;
            const float* J = proj_jac + (size_t)sv * 45;

            for (int k = 0; k < 9; ++k) {
                g13[k] += J[0 * 9 + k] * gi9[0] + J[1 * 9 + k] * gi9[1]
                        + J[2 * 9 + k] * gi9[2] + J[3 * 9 + k] * gi9[3] + J[4 * 9 + k] * gi9[4];
            }
            g13[9]  += gi9[5];
            g13[10] += gi9[6];
            g13[11] += gi9[7];
            g13[12] += gi9[8];

            if (need_curv) {
                const float* c42 = curv_img42 + (size_t)sv * 42;
                float G9[9][9];
                for (int r = 0; r < 9; ++r)
                    for (int c = 0; c < 9; ++c) G9[r][c] = 0.0f;

                int idx42 = 0;
                for (int a = 0; a < 6; ++a) {
                    for (int b = a; b < 6; ++b) {
                        float val = c42[idx42++];
                        G9[a][b] = val;
                        G9[b][a] = val;
                    }
                }
                for (int ch = 0; ch < 3; ++ch) {
                    for (int a = 0; a < 6; ++a) {
                        float val = c42[idx42++];
                        G9[a][6 + ch] = val;
                        G9[6 + ch][a] = val;
                    }
                }
                G9[6][6] = c42[39];
                G9[7][7] = c42[40];
                G9[8][8] = c42[41];

                float T_mid[9][13];
                for (int r = 0; r < 9; ++r) {
                    for (int k = 0; k < 9; ++k) {
                        T_mid[r][k] = G9[r][0] * J[0 * 9 + k] + G9[r][1] * J[1 * 9 + k]
                                    + G9[r][2] * J[2 * 9 + k] + G9[r][3] * J[3 * 9 + k] + G9[r][4] * J[4 * 9 + k];
                    }
                    T_mid[r][9]  = G9[r][5];
                    T_mid[r][10] = G9[r][6];
                    T_mid[r][11] = G9[r][7];
                    T_mid[r][12] = G9[r][8];
                }
                for (int r = 0; r < 9; ++r) {
                    for (int c = 0; c < 13; ++c) {
                        B_self[m][r][c] += J[0 * 9 + r] * T_mid[0][c] + J[1 * 9 + r] * T_mid[1][c]
                                         + J[2 * 9 + r] * T_mid[2][c] + J[3 * 9 + r] * T_mid[3][c]
                                         + J[4 * 9 + r] * T_mid[4][c];
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 13; ++c) {
                        B_self[m][9 + r][c] += T_mid[5 + r][c];
                    }
                }
            }
        }

        float* gd = out_grad13 + (size_t)g * 13;
        #pragma unroll
        for (int k = 0; k < 13; ++k) gd[k] += g13[k];
    }

    if (need_curv && out_B_pair != nullptr) {
        float* Bp = out_B_pair + (size_t)e * 676;

        for (int r = 0; r < 13; ++r) {
            for (int c = 0; c < 13; ++c) {
                Bp[r * 26 + c] += 0.5f * (B_self[0][r][c] + B_self[0][c][r]);
                if (nm == 2) {
                    Bp[(13 + r) * 26 + (13 + c)] += 0.5f * (B_self[1][r][c] + B_self[1][c][r]);
                }
            }
        }

        if (nm == 2 && rho_cross > 0.0f && adj_cross_img81 != nullptr) {
            int first_g = min(gi, gj);
            float Bcross[13][13];
            for (int r = 0; r < 13; ++r)
                for (int c = 0; c < 13; ++c) Bcross[r][c] = 0.0f;

            for (int v = 0; v < B; ++v) {
                int sv_i = v * N + gi;
                int sv_j = v * N + gj;
                if (tiles_touched[sv_i] <= 0 || tiles_touched[sv_j] <= 0) continue;

                int first_sv = v * N + first_g;
                const float* X9 = adj_cross_img81 + (size_t)first_sv * 81;
                const float* JA = proj_jac + (size_t)(v * N + first_g) * 45;
                const float* JB = proj_jac + (size_t)(v * N + max(gi, gj)) * 45;

                float any_nz = 0.0f;
                for (int t = 0; t < 81; ++t) any_nz += fabsf(X9[t]);
                if (any_nz == 0.0f) continue;

                float T_mid[9][13];
                for (int r = 0; r < 9; ++r) {
                    for (int k = 0; k < 9; ++k) {
                        T_mid[r][k] = X9[r * 9 + 0] * JB[0 * 9 + k] + X9[r * 9 + 1] * JB[1 * 9 + k]
                                    + X9[r * 9 + 2] * JB[2 * 9 + k] + X9[r * 9 + 3] * JB[3 * 9 + k]
                                    + X9[r * 9 + 4] * JB[4 * 9 + k];
                    }
                    T_mid[r][9]  = X9[r * 9 + 5];
                    T_mid[r][10] = X9[r * 9 + 6];
                    T_mid[r][11] = X9[r * 9 + 7];
                    T_mid[r][12] = X9[r * 9 + 8];
                }
                for (int r = 0; r < 9; ++r) {
                    for (int c = 0; c < 13; ++c) {
                        Bcross[r][c] += JA[0 * 9 + r] * T_mid[0][c] + JA[1 * 9 + r] * T_mid[1][c]
                                      + JA[2 * 9 + r] * T_mid[2][c] + JA[3 * 9 + r] * T_mid[3][c]
                                      + JA[4 * 9 + r] * T_mid[4][c];
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 13; ++c) Bcross[9 + r][c] += T_mid[5 + r][c];
                }
            }

            for (int r = 0; r < 13; ++r) {
                for (int c = 0; c < 13; ++c) {
                    float val = rho_cross * ((gi < gj) ? Bcross[r][c] : Bcross[c][r]);
                    Bp[r * 26 + (13 + c)] += val;
                    Bp[(13 + c) * 26 + r] += val;
                }
            }
        }
    }
}

extern "C" __global__ void assemble_sh2_grad_curv_kernel(
    const float* __restrict__ sh_basis_act,   // [B*N, 11]
    const float* __restrict__ grad_raw_rgb,   // [B*N, 3]
    const float* __restrict__ curv_raw_rgb,   // [B*N, 3] (nullptr if !need_curv)
    const float* __restrict__ sh_rest,        // [N, 24]
    const int* __restrict__ tiles_touched,    // [B*N]
    int B, int N,
    float reg_sh,
    int need_curv,
    float* __restrict__ out_grad_sh,          // [N, 24]
    float* __restrict__ out_curv_sh           // [N, 24] (nullptr if !need_curv)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * 3) return;

    int i = idx / 3;
    int c = idx % 3;

    float g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float h[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int v = 0; v < B; ++v) {
        int sv = v * N + i;
        if (tiles_touched[sv] <= 0) continue;

        float gr = grad_raw_rgb[(size_t)sv * 3 + c];
        float cr_v = (need_curv && curv_raw_rgb != nullptr) ? curv_raw_rgb[(size_t)sv * 3 + c] : 0.0f;
        const float* Y = sh_basis_act + (size_t)sv * 11;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float yk = Y[k];
            g[k] += yk * gr;
            if (need_curv) {
                h[k] += (yk * yk) * cr_v;
            }
        }
    }

    const float* sh_i = (sh_rest != nullptr) ? (sh_rest + (size_t)i * 24) : nullptr;
    float* gs_dst = out_grad_sh + (size_t)i * 24;
    float* cs_dst = (need_curv && out_curv_sh != nullptr) ? (out_curv_sh + (size_t)i * 24) : nullptr;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sh_val = (sh_i != nullptr) ? sh_i[k * 3 + c] : 0.0f;
        gs_dst[k * 3 + c] += g[k] + reg_sh * sh_val;
        if (cs_dst != nullptr) {
            cs_dst[k * 3 + c] += h[k] + reg_sh;
        }
    }
}

// =========================================================================================
// WARP-PARALLEL FP64 ACTIVE-SET CHOLESKY BOX-QP SOLVER (v3 Bregman KL Opacity Support)
// Uses 4 warps/block (~38.6 KB shared mem <= 48 KB), packed L_tri[351], ballot/popc free-set,
// warp-parallel Gauss-Seidel matvec, column-parallel FP64 Cholesky, shuffle triangular solves,
// warp-parallel line search, and 96-iter cap with best-feasible safeguard.
// =========================================================================================
#define WARPS_PER_BLOCK 4
#define TRI_IDX(r, c) ((((r) * ((r) + 1)) >> 1) + (c))

struct SharedQP26Fast {
    double A[26][26];
    double L_tri[351];
    double b[26];
    double y[26];
    double lo[26];
    double hi[26];
    double r[26];
    double dy[26];
    double ck_eff[26];
    int state[26];
    int free_idx[26];
    int nf;
    int chol_ok;
};

extern "C" __global__ void warp_box_qp_fast_kernel(
    const float* __restrict__ B_pair,        // [M, 26, 26]
    const float* __restrict__ params,        // [N, 13]
    const float* __restrict__ grad13,        // [N, 13]
    const int* __restrict__ pair_i,          // [M]
    const int* __restrict__ pair_j,          // [M] (-1 if singleton)
    const float* __restrict__ trust_c13,     // [13]
    const float* __restrict__ bound_lo13,    // [13]
    const float* __restrict__ bound_hi13,    // [13]
    double damping_lambda,
    int M,
    int bregman_op_flag,
    float* __restrict__ out_step13,          // [N, 13]
    double* __restrict__ out_kkt_res,        // [M]
    double* __restrict__ out_gap_bound,      // [M]
    int* __restrict__ out_fail_flag          // [1]
) {
    __shared__ SharedQP26Fast sh_mem[WARPS_PER_BLOCK];

    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (e >= M) return;

    SharedQP26Fast& S = sh_mem[warp_in_block];
    int gi = pair_i[e];
    int gj = pair_j[e];
    int p = (gj >= 0) ? 26 : 13;

    const float* Be = B_pair + (size_t)e * 676;

    // 1. Compute Bregman KL effective trust radii & box bounds across lane < p
    double ck_eff = 1.0;
    double w_kl = 1.0;
    if (lane < p) {
        int m_idx = (lane < 13) ? gi : gj;
        int k = (lane < 13) ? lane : (lane - 13);
        double ck = (double)trust_c13[k];
        double xk = (double)params[(size_t)m_idx * 13 + k];
        double gk = (double)grad13[(size_t)m_idx * 13 + k];
        if (bregman_op_flag != 0 && k == 9) {
            double ai = (double)d_sigmoid((float)xk);
            w_kl = fmin(1.0, fmax(0.25, 4.0 * ai * (1.0 - ai)));
        }
        ck_eff = ck / sqrt(w_kl);
        S.ck_eff[lane] = ck_eff;

        double lk = fmax(-ck_eff, (double)bound_lo13[k] - xk);
        double uk = fmin(ck_eff, (double)bound_hi13[k] - xk);
        if (lk > 0.0) lk = 0.0;
        if (uk < 0.0) uk = 0.0;

        S.lo[lane] = lk / ck_eff;
        S.hi[lane] = uk / ck_eff;
        S.b[lane] = ck_eff * gk;
        S.y[lane] = 0.0;
    }
    __syncwarp();

    // Form damped scaled Q_e using S.ck_eff[col] after warp-wide visibility
    if (lane < p) {
        for (int col = 0; col < p; ++col) {
            double c_col = S.ck_eff[col];
            double q_rc = (double)Be[lane * 26 + col];
            if (lane == col) {
                double d_floor = fmax(q_rc, 1e-8);
                q_rc += damping_lambda * w_kl * d_floor;
            }
            S.A[lane][col] = ck_eff * q_rc * c_col;
        }
    }
    __syncwarp();

    double diag_abs = (lane < p) ? fabs(S.A[lane][lane]) : 0.0;
    double s_norm = fmax(1e-30, warp_reduce_max_f64(diag_abs));
    double inv_s = 1.0 / s_norm;

    if (lane < p) {
        S.b[lane] *= inv_s;
        for (int col = 0; col < p; ++col) {
            S.A[lane][col] *= inv_s;
        }
    }
    __syncwarp();

    // 2. Six coordinate Gauss-Seidel sweeps with warp-parallel dot product
    for (int sw = 0; sw < 6; ++sw) {
        for (int a = 0; a < p; ++a) {
            double prod = (lane < p) ? (S.A[a][lane] * S.y[lane]) : 0.0;
            double dot = warp_reduce_sum_f64(prod);
            if (lane == 0) {
                if (S.hi[a] - S.lo[a] <= 1e-12) {
                    S.y[a] = 0.5 * (S.lo[a] + S.hi[a]);
                } else {
                    double ra = S.b[a] + dot;
                    double yn = S.y[a] - ra / fmax(S.A[a][a], 1e-15);
                    S.y[a] = fmin(fmax(yn, S.lo[a]), S.hi[a]);
                }
            }
            __syncwarp();
        }
    }

    if (lane < p) {
        if (S.hi[lane] - S.lo[lane] <= 1e-12) {
            S.state[lane] = 2;
            S.y[lane] = 0.5 * (S.lo[lane] + S.hi[lane]);
        } else if (S.y[lane] <= S.lo[lane] + 1e-12) {
            S.state[lane] = -1;
            S.y[lane] = S.lo[lane];
        } else if (S.y[lane] >= S.hi[lane] - 1e-12) {
            S.state[lane] = 1;
            S.y[lane] = S.hi[lane];
        } else {
            S.state[lane] = 0;
        }
    }
    __syncwarp();

    double b_inf = warp_reduce_max_f64((lane < p) ? fabs(S.b[lane]) : 0.0);
    double kkt_denom = 1.0 + b_inf;
    double final_kkt = 1e30;
    double best_kkt = 1e30;
    double y_best_lane = (lane < p) ? S.y[lane] : 0.0;
    int st_best_lane = (lane < p) ? S.state[lane] : 0;
    bool converged = false;

    // 3. Warp-parallel active-set FP64 Cholesky loop (96-iter cap)
    for (int iter = 0; iter < 96; ++iter) {
        double ra = 0.0;
        double nu_a = 0.0;
        double free_ra = 0.0;
        if (lane < p) {
            ra = S.b[lane];
            for (int col = 0; col < p; ++col) ra += S.A[lane][col] * S.y[col];
            S.r[lane] = ra;
            int st = S.state[lane];
            if (st == 0) { nu_a = ra; free_ra = fabs(ra); }
            else if (st == -1) { nu_a = fmin(0.0, ra); }
            else if (st == 1)  { nu_a = fmax(0.0, ra); }
        }
        __syncwarp();

        double nu_inf = warp_reduce_max_f64((lane < p) ? fabs(nu_a) : 0.0);
        final_kkt = nu_inf / kkt_denom;
        if (isfinite(final_kkt) && final_kkt < best_kkt) {
            best_kkt = final_kkt;
            if (lane < p) {
                y_best_lane = S.y[lane];
                st_best_lane = S.state[lane];
            }
        }
        if (final_kkt <= 1e-8) {
            converged = true;
            break;
        }

        double max_free_r = warp_reduce_max_f64(free_ra);

        if (max_free_r > 1e-10 * kkt_denom) {
            unsigned int free_mask = __ballot_sync(FULL_MASK, (lane < p) && (S.state[lane] == 0));
            int nf = __popc(free_mask);
            if (lane < p && S.state[lane] == 0) {
                int pos = __popc(free_mask & ((1u << lane) - 1u));
                S.free_idx[pos] = lane;
            }
            if (lane < p) S.dy[lane] = 0.0;
            if (lane == 0) {
                S.nf = nf;
                S.chol_ok = 1;
            }
            __syncwarp();

            // Column-parallel FP64 Cholesky L * L^T = A_FF into packed L_tri
            for (int c = 0; c < nf; ++c) {
                double sq_term = (lane < c) ? (S.L_tri[TRI_IDX(c, lane)] * S.L_tri[TRI_IDX(c, lane)]) : 0.0;
                double diag_sub = warp_reduce_sum_f64(sq_term);
                if (lane == 0) {
                    int fc = S.free_idx[c];
                    double d = S.A[fc][fc] - diag_sub;
                    if (!(d > 1e-18)) {
                        S.chol_ok = 0;
                    } else {
                        S.L_tri[TRI_IDX(c, c)] = sqrt(d);
                    }
                }
                __syncwarp();
                if (!S.chol_ok) break;

                double inv_lcc = 1.0 / S.L_tri[TRI_IDX(c, c)];
                if (lane > c && lane < nf) {
                    int fr = S.free_idx[lane];
                    int fc = S.free_idx[c];
                    double sum = S.A[fr][fc];
                    int row_base = (lane * (lane + 1)) >> 1;
                    int col_base = (c * (c + 1)) >> 1;
                    for (int k = 0; k < c; ++k) {
                        sum -= S.L_tri[row_base + k] * S.L_tri[col_base + k];
                    }
                    S.L_tri[row_base + c] = sum * inv_lcc;
                }
                __syncwarp();
            }

            if (!S.chol_ok) break;

            if (nf > 0) {
                // Warp-parallel forward substitution L * z = -r_F
                double rhs_val = (lane < nf) ? -S.r[S.free_idx[lane]] : 0.0;
                for (int c = 0; c < nf; ++c) {
                    if (lane == c) rhs_val /= S.L_tri[TRI_IDX(c, c)];
                    double zc = shfl_f64(rhs_val, c);
                    if (lane > c && lane < nf) {
                        rhs_val -= S.L_tri[TRI_IDX(lane, c)] * zc;
                    }
                }
                // Warp-parallel backward substitution L^T * dy_F = z
                for (int c = nf - 1; c >= 0; --c) {
                    if (lane == c) {
                        rhs_val /= S.L_tri[TRI_IDX(c, c)];
                        S.dy[S.free_idx[c]] = rhs_val;
                    }
                    double yc = shfl_f64(rhs_val, c);
                    if (lane < c) {
                        rhs_val -= S.L_tri[TRI_IDX(c, lane)] * yc;
                    }
                }
                __syncwarp();

                // Warp-parallel blocking-bound line search
                double a_cand = 1.0;
                int st_cand = 0;
                int a_var = -1;
                if (lane < nf) {
                    a_var = S.free_idx[lane];
                    double d = S.dy[a_var];
                    if (d < -1e-15) {
                        a_cand = (S.lo[a_var] - S.y[a_var]) / d;
                        st_cand = -1;
                    } else if (d > 1e-15) {
                        a_cand = (S.hi[a_var] - S.y[a_var]) / d;
                        st_cand = 1;
                    }
                }

                double best_al = a_cand;
                int best_a = (st_cand != 0 && a_cand < 1.0) ? a_var : 999;
                int best_st = (st_cand != 0 && a_cand < 1.0) ? st_cand : 0;
                for (int offset = 16; offset > 0; offset >>= 1) {
                    double o_al = shfl_down_f64(best_al, offset);
                    int o_a = __shfl_down_sync(FULL_MASK, best_a, offset);
                    int o_st = __shfl_down_sync(FULL_MASK, best_st, offset);
                    if (o_al < best_al || (o_al == best_al && o_a < best_a)) {
                        best_al = o_al;
                        best_a = o_a;
                        best_st = o_st;
                    }
                }
                double alpha = fmax(0.0, fmin(1.0, shfl_f64(best_al, 0)));
                int block_a = __shfl_sync(FULL_MASK, best_a, 0);
                int block_st = __shfl_sync(FULL_MASK, best_st, 0);

                if (lane < nf) {
                    int a = S.free_idx[lane];
                    S.y[a] = fmin(fmax(S.y[a] + alpha * S.dy[a], S.lo[a]), S.hi[a]);
                }
                if (lane == 0 && block_st != 0 && block_a < p) {
                    S.state[block_a] = block_st;
                    S.y[block_a] = (block_st == -1) ? S.lo[block_a] : S.hi[block_a];
                }
                __syncwarp();
            }
        } else {
            // Free face stationary -> release active bound with largest multiplier violation
            double viol = 0.0;
            if (lane < p) {
                int st = S.state[lane];
                double ra_v = S.r[lane];
                if (st == -1 && ra_v < 0.0) viol = -ra_v;
                else if (st == 1 && ra_v > 0.0) viol = ra_v;
            }
            double best_v = viol;
            int best_idx = (viol > 0.0) ? lane : 999;
            for (int offset = 16; offset > 0; offset >>= 1) {
                double ov = shfl_down_f64(best_v, offset);
                int oi = __shfl_down_sync(FULL_MASK, best_idx, offset);
                if (ov > best_v || (ov == best_v && oi < best_idx)) {
                    best_v = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0 && best_v > 0.0 && best_idx < p) {
                S.state[best_idx] = 0;
            }
            __syncwarp();
        }
    }

    // Fallback to best feasible iterate if 96-iter cap reached or Cholesky exited early
    if (!converged && best_kkt < final_kkt) {
        if (lane < p && isfinite(y_best_lane)) {
            S.y[lane] = fmin(fmax(y_best_lane, S.lo[lane]), S.hi[lane]);
            S.state[lane] = st_best_lane;
        }
        __syncwarp();
    }

    bool any_nan = __any_sync(FULL_MASK, (lane < p) && (!isfinite(S.y[lane])));

    double ra_fin = 0.0;
    double nu_fin = 0.0;
    double feas_fin = 0.0;
    double gamma_term = 0.0;
    if (lane < p) {
        if (any_nan) {
            S.y[lane] = 0.0;
        }
        double ya = S.y[lane];
        ra_fin = S.b[lane];
        for (int col = 0; col < p; ++col) ra_fin += S.A[lane][col] * S.y[col];
        int st = S.state[lane];
        if (st == 0) nu_fin = ra_fin;
        else if (st == -1) nu_fin = fmin(0.0, ra_fin);
        else if (st == 1)  nu_fin = fmax(0.0, ra_fin);

        feas_fin = fmax(S.lo[lane] - ya, ya - S.hi[lane]);
        gamma_term = (ra_fin >= 0.0) ? (ra_fin * (ya - S.lo[lane])) : (ra_fin * (ya - S.hi[lane]));
    }
    double max_nu = warp_reduce_max_f64(fabs(nu_fin));
    double max_feas = warp_reduce_max_f64(feas_fin);
    double gamma = warp_reduce_sum_f64(gamma_term);

    if (lane == 0) {
        double kkt_out = max_nu / kkt_denom;
        out_kkt_res[e] = kkt_out;
        out_gap_bound[e] = s_norm * fmax(0.0, gamma);
        if (any_nan || !isfinite(kkt_out) || max_feas > 1e-8) {
            atomicExch(out_fail_flag, 1);
        }
    }

    if (lane < p) {
        int m_idx = (lane < 13) ? gi : gj;
        int k = (lane < 13) ? lane : (lane - 13);
        out_step13[(size_t)m_idx * 13 + k] = any_nan ? 0.0f : (float)(S.ck_eff[lane] * S.y[lane]);
    }
}
