// Native CUDA C++ Kernels (NVRTC compute_86, C++17) for Stage 4 Object Separation:
//   (1) project_gaussians_geom_kernel: world-space xyz + linear scales + quats_wxyz + opacity_logit -> 2D conic & tile bbox
//   (2) emit_tile_keys_kernel & find_tile_ranges_kernel: depth-sorted tile key emission & CSR range lookup
//   (3) render_median_depth_zbuf_kernel: 16x16 tile front-to-back median depth (T <= 0.50), alpha map, & top splat ID

typedef unsigned long long size_t;

#define TILE_SIZE 16
#define TILE_PIXELS 256

__device__ __forceinline__ float d_sigmoid(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = expf(x);
        return z / (1.0f + z);
    }
}

// Convert unit quaternion (qw, qx, qy, qz) to 3x3 rotation matrix Rg (row-major)
__device__ __forceinline__ void quat_wxyz_to_rotmat(
    float qw, float qx, float qy, float qz, float R[9]
) {
    float n2 = qw * qw + qx * qx + qy * qy + qz * qz;
    if (n2 <= 1e-12f) {
        R[0] = 1.0f; R[1] = 0.0f; R[2] = 0.0f;
        R[3] = 0.0f; R[4] = 1.0f; R[5] = 0.0f;
        R[6] = 0.0f; R[7] = 0.0f; R[8] = 1.0f;
        return;
    }
    float inv_n = rsqrtf(n2);
    qw *= inv_n;
    qx *= inv_n;
    qy *= inv_n;
    qz *= inv_n;

    float xx = qx * qx, yy = qy * qy, zz = qz * qz;
    float xy = qx * qy, xz = qx * qz, yz = qy * qz;
    float wx = qw * qx, wy = qw * qy, wz = qw * qz;

    R[0] = 1.0f - 2.0f * (yy + zz);
    R[1] = 2.0f * (xy - wz);
    R[2] = 2.0f * (xz + wy);

    R[3] = 2.0f * (xy + wz);
    R[4] = 1.0f - 2.0f * (xx + zz);
    R[5] = 2.0f * (yz - wx);

    R[6] = 2.0f * (xz - wy);
    R[7] = 2.0f * (yz + wx);
    R[8] = 1.0f - 2.0f * (xx + yy);
}

__device__ __forceinline__ void eval_M_from_quat_Rv(
    float qw, float qx, float qy, float qz, const float Rv[9], float M[9]
) {
    float Rg[9];
    quat_wxyz_to_rotmat(qw, qx, qy, qz, Rg);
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

extern "C" __global__ void project_gaussians_geom_kernel(
    const float* __restrict__ xyz,           // [N, 3]
    const float* __restrict__ scales,        // [N, 3] (linear > 0)
    const float* __restrict__ quats_wxyz,    // [N, 4]
    const float* __restrict__ opacity_logit, // [N]
    const float* __restrict__ cam_R,         // [B, 9]
    const float* __restrict__ cam_C,         // [B, 3]
    const float* __restrict__ cam_K,         // [B, 4] (fx, fy, cx, cy)
    int B, int N, int W, int H, int tiles_x, int tiles_y,
    float alpha_thresh,
    float* __restrict__ proj_data,           // [B*N, 7] (ux, uy, con_x, con_y, con_z, alpha, depth)
    int* __restrict__ tile_bbox,             // [B*N, 4] (tx0, ty0, tx1, ty1)
    float* __restrict__ depths,              // [B*N]
    int* __restrict__ tiles_touched          // [B*N]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;

    int v = idx / N;
    int i = idx % N;

    float ai = d_sigmoid(opacity_logit[i]);
    if (ai < alpha_thresh) {
        tiles_touched[idx] = 0;
        depths[idx] = 0.0f;
        return;
    }

    const float* Rv = cam_R + v * 9;
    const float* Cv = cam_C + v * 3;
    float fx = cam_K[v * 4 + 0];
    float fy = cam_K[v * 4 + 1];
    float cx = cam_K[v * 4 + 2];
    float cy = cam_K[v * 4 + 3];

    float dx0 = xyz[i * 3 + 0] - Cv[0];
    float dy0 = xyz[i * 3 + 1] - Cv[1];
    float dz0 = xyz[i * 3 + 2] - Cv[2];

    float px0 = Rv[0] * dx0 + Rv[1] * dy0 + Rv[2] * dz0;
    float py0 = Rv[3] * dx0 + Rv[4] * dy0 + Rv[5] * dz0;
    float pz0 = Rv[6] * dx0 + Rv[7] * dy0 + Rv[8] * dz0;
    if (pz0 <= 0.05f) {
        tiles_touched[idx] = 0;
        depths[idx] = 0.0f;
        return;
    }

    const float* q = quats_wxyz + (size_t)i * 4;
    float M0[9];
    eval_M_from_quat_Rv(q[0], q[1], q[2], q[3], Rv, M0);

    float sx = fmaxf(scales[i * 3 + 0], 1e-8f);
    float sy = fmaxf(scales[i * 3 + 1], 1e-8f);
    float sz = fmaxf(scales[i * 3 + 2], 1e-8f);
    float e2x = sx * sx;
    float e2y = sy * sy;
    float e2z = sz * sz;

    float Sc0[6];
    eval_Sc_from_M_e2(M0, e2x, e2y, e2z, Sc0);

    float ux, uy, Sxx, Sxy, Syy;
    if (!eval_2d_from_p_Sc(px0, py0, pz0, Sc0, fx, fy, cx, cy, W, H, ux, uy, Sxx, Sxy, Syy)) {
        tiles_touched[idx] = 0;
        depths[idx] = 0.0f;
        return;
    }

    float det = Sxx * Syy - Sxy * Sxy;
    if (det <= 1e-10f) {
        tiles_touched[idx] = 0;
        depths[idx] = 0.0f;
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
    float max_rad = fmaxf(64.0f, 0.15f * (float)max(W, H));
    float rad_sigma = fminf(3.0f, sqrtf(2.0f * pwr_cut));
    float rad = fminf(ceilf(rad_sigma * sqrtf(lam_max)), max_rad);

    if (ux + rad < 0.0f || ux - rad >= (float)W || uy + rad < 0.0f || uy - rad >= (float)H) {
        tiles_touched[idx] = 0;
        depths[idx] = 0.0f;
        return;
    }

    int tx0 = max(0, min(tiles_x, (int)floorf((ux - rad) / (float)TILE_SIZE)));
    int ty0 = max(0, min(tiles_y, (int)floorf((uy - rad) / (float)TILE_SIZE)));
    int tx1 = max(0, min(tiles_x, (int)floorf((ux + rad) / (float)TILE_SIZE) + 1));
    int ty1 = max(0, min(tiles_y, (int)floorf((uy + rad) / (float)TILE_SIZE) + 1));

    int nt = max(0, tx1 - tx0) * max(0, ty1 - ty0);
    if (nt <= 0) {
        tiles_touched[idx] = 0;
        depths[idx] = 0.0f;
        return;
    }

    float* pd = proj_data + (size_t)idx * 7;
    pd[0] = ux;
    pd[1] = uy;
    pd[2] = con_x;
    pd[3] = con_y;
    pd[4] = con_z;
    pd[5] = ai;
    pd[6] = pz0;

    tile_bbox[idx * 4 + 0] = tx0;
    tile_bbox[idx * 4 + 1] = ty0;
    tile_bbox[idx * 4 + 2] = tx1;
    tile_bbox[idx * 4 + 3] = ty1;
    depths[idx] = pz0;
    tiles_touched[idx] = nt;
}

extern "C" __global__ void emit_tile_keys_kernel(
    const int* __restrict__ tile_bbox,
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
    int tx0 = tile_bbox[idx * 4 + 0];
    int ty0 = tile_bbox[idx * 4 + 1];
    int tx1 = tile_bbox[idx * 4 + 2];
    int ty1 = tile_bbox[idx * 4 + 3];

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

extern "C" __global__ void render_median_depth_zbuf_kernel(
    const int* __restrict__ tile_ranges,
    const int* __restrict__ sorted_vals,
    const float* __restrict__ proj_data, // [B*N, 7] (ux, uy, con_x, con_y, con_z, alpha, depth)
    int B, int N, int W, int H, int tiles_x, int tiles_y,
    float alpha_thresh,
    float* __restrict__ median_depth,    // [B, H, W]
    float* __restrict__ alpha_map_out,   // [B, H, W]
    int* __restrict__ top_splat_id       // [B, H, W]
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
            median_depth[pix] = 0.0f;
            alpha_map_out[pix] = 0.0f;
            top_splat_id[pix] = -1;
        }
        return;
    }

    float px = (float)px_i + 0.5f;
    float py = (float)py_i + 0.5f;
    float T = 1.0f;
    float weighted_depth_sum = 0.0f;
    float best_w = -1.0f;
    int best_id = -1;
    float med_depth = 0.0f;
    bool med_found = false;
    bool done = !inside;

    __shared__ float sh_pd[TILE_PIXELS * 7];
    __shared__ int sh_sid[TILE_PIXELS];
    int tid = threadIdx.y * TILE_SIZE + threadIdx.x;

    for (int base = r_start; base < r_end; base += TILE_PIXELS) {
        if (__syncthreads_and(done)) break;

        int load_k = base + tid;
        if (load_k < r_end) {
            int sv = sorted_vals[load_k];
            sh_sid[tid] = sv % N;
            const float* src = proj_data + (size_t)sv * 7;
            #pragma unroll
            for (int m = 0; m < 7; ++m) {
                sh_pd[tid * 7 + m] = src[m];
            }
        }
        __syncthreads();

        int count = min(TILE_PIXELS, r_end - base);
        if (!done) {
            for (int j = 0; j < count; ++j) {
                const float* pd = sh_pd + j * 7;
                float dx = px - pd[0];
                float dy = py - pd[1];
                float pwr = 0.5f * (pd[2] * dx * dx + 2.0f * pd[3] * dx * dy + pd[4] * dy * dy);
                if (pwr > 8.0f) continue;

                float ga = fminf(0.99f, pd[5] * expf(-pwr));
                if (ga < alpha_thresh) continue;

                float depth_k = pd[6];
                float w = T * ga;
                weighted_depth_sum += w * depth_k;

                if (!med_found && (T - w) <= 0.50f) {
                    med_depth = depth_k;
                    med_found = true;
                }
                if (w > best_w) {
                    best_w = w;
                    best_id = sh_sid[j];
                }

                T *= (1.0f - ga);
                if (T < 1e-4f) {
                    done = true;
                    break;
                }
            }
        }
        __syncthreads();
    }

    if (inside) {
        float alpha_map = 1.0f - T;
        if (!med_found) {
            if (alpha_map > 0.05f) {
                med_depth = weighted_depth_sum / fmaxf(alpha_map, 1e-6f);
            } else {
                med_depth = 0.0f;
            }
        }
        if (alpha_map <= 0.05f) {
            best_id = -1;
        }
        size_t pix = ((size_t)v * H + py_i) * W + px_i;
        median_depth[pix] = med_depth;
        alpha_map_out[pix] = alpha_map;
        top_splat_id[pix] = best_id;
    }
}
