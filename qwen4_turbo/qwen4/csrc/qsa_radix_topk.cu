#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int LO_Q = 960;           // 120 << 3
constexpr int HI_Q = 1208;          // 151 << 3
constexpr int NBINS = 256;
constexpr int BLOCK = 256;
constexpr int NBANKS = 4;
constexpr int SMEM_CAND_CAP = 1024;
constexpr uint32_t MAX_VALID_F32 = 0x7F800000u;  // +inf; rejects negatives, -inf, and +/-NaN

__device__ __forceinline__ int score_to_bin(uint32_t u) {
    int q11 = static_cast<int>(u >> 20);
    if (q11 < LO_Q) return 0;
    if (q11 >= HI_Q) return 249;
    return q11 - (LO_Q - 1);
}

__device__ __forceinline__ void block_prefix_256(
    int32_t my_h,
    int tid,
    int lane,
    int warp,
    int32_t* __restrict__ warp_sums,
    int32_t& out_le,
    int32_t& out_tot
) {
    int32_t wv = my_h;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t t = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) wv += t;
    }
    if (lane == 31) warp_sums[warp] = wv;
    __syncthreads();
    if (warp == 0) {
        int32_t ws = (lane < 8) ? warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t t = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += t;
        }
        if (lane < 8) warp_sums[lane] = ws;
    }
    __syncthreads();
    out_le = wv + (warp > 0 ? warp_sums[warp - 1] : 0);
    out_tot = warp_sums[7];
}

template <bool HAS_ROW_MAP, bool BLK_IS_U16, bool HAS_VIS>
__global__ void qsa_radix_topk_cuda_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ vis,
    void* __restrict__ out_idx_void,
    int32_t* __restrict__ out_nv,
    int32_t* __restrict__ cand_val,
    int32_t* __restrict__ cand_idx,
    const int64_t* __restrict__ row_map,
    int32_t Q_LEN,
    int32_t N_KEYS,
    int32_t K_TAKE,
    int32_t CAND_CAP,
    int64_t s_sq,
    int64_t o_sq,
    int64_t c_sq
) {
    const int64_t row = blockIdx.x;
    if (row >= Q_LEN) return;
    const int64_t out_row = HAS_ROW_MAP ? row_map[row] : row;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bank = warp & (NBANKS - 1);
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    int32_t n_lim = N_KEYS;
    if constexpr (HAS_VIS) {
        int32_t v = vis[row];
        if (v < n_lim) n_lim = v;
    }
    if (K_TAKE <= 0 || n_lim <= 0) {
        if (tid == 0) out_nv[out_row] = 0;
        return;
    }

    const float* __restrict__ row_s = scores + row * s_sq;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_s) & 15u) == 0u);
    const int32_t n_vec = aligned16 ? (n_lim >> 2) : 0;
    const int32_t tail_base = n_vec << 2;
    const float4* __restrict__ row_s4 = aligned16 ? reinterpret_cast<const float4*>(row_s) : nullptr;

    __shared__ int32_t shist[NBANKS][NBINS];
    __shared__ int32_t warp_sums[8];
    __shared__ uint32_t s_cv[SMEM_CAND_CAP];
    __shared__ int32_t s_ci[SMEM_CAND_CAP];
    __shared__ int32_t s_out[SMEM_CAND_CAP];
    __shared__ int32_t s_bstar;
    __shared__ int32_t s_gtstar;
    __shared__ int32_t s_cntstar;
    __shared__ int32_t s_gt_cur;
    __shared__ int32_t s_eq_cur;
    __shared__ int32_t s_c_cur;

    const bool use_smem_out = (K_TAKE <= SMEM_CAND_CAP);

    auto write_global_out = [&](int32_t pos, int32_t idx) __attribute__((always_inline)) {
        if constexpr (BLK_IS_U16) {
            reinterpret_cast<int16_t*>(out_idx_void)[out_row * o_sq + pos] = static_cast<int16_t>(idx);
        } else {
            reinterpret_cast<int32_t*>(out_idx_void)[out_row * o_sq + pos] = idx;
        }
    };

    auto write_out = [&](int32_t pos, int32_t idx) __attribute__((always_inline)) {
        if (use_smem_out) {
            s_out[pos] = idx;
        } else {
            write_global_out(pos, idx);
        }
    };

    // Sort selected block indices ascending in SMEM via Bitonic Sort and emit coalesced global stores.
    // Preserves strict ascending block order required by downstream QSA CSR superblock merging & L2 locality.
    auto finalize_sorted_out = [&](int32_t count) __attribute__((always_inline)) {
        if (!use_smem_out || count <= 0) return;
        __syncthreads();
        int32_t k_pad = 1;
        while (k_pad < count) k_pad <<= 1;
        for (int32_t i = count + tid; i < k_pad; i += BLOCK) {
            s_out[i] = 0x7FFFFFFF;
        }
        __syncthreads();
        for (int32_t k = 2; k <= k_pad; k <<= 1) {
            for (int32_t j = k >> 1; j > 0; j >>= 1) {
                for (int32_t i = tid; i < k_pad; i += BLOCK) {
                    int32_t ixj = i ^ j;
                    if (ixj > i) {
                        int32_t a = s_out[i];
                        int32_t b = s_out[ixj];
                        bool asc = ((i & k) == 0);
                        if (asc ? (a > b) : (a < b)) {
                            s_out[i] = b;
                            s_out[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int32_t i = tid; i < count; i += BLOCK) {
            write_global_out(i, s_out[i]);
        }
    };

    // Zero 4-banked histogram (4 * 256 = 1024 ints, 4 per thread)
    #pragma unroll
    for (int b = 0; b < NBANKS; ++b) {
        shist[b][tid] = 0;
    }
    __syncthreads();

    // Scan 1: vectorized float4 streaming loads -> 4-banked 256-bin SMEM histogram
    if (aligned16) {
        for (int32_t i = tid; i < n_vec; i += BLOCK) {
            float4 v4 = __ldcs(&row_s4[i]);
            float vals[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t u = __float_as_uint(vals[j] + 0.0f);
                if (u <= MAX_VALID_F32) {
                    atomicAdd(&shist[bank][score_to_bin(u)], 1);
                }
            }
        }
        if (tail_base + tid < n_lim) {
            uint32_t u = __float_as_uint(row_s[tail_base + tid] + 0.0f);
            if (u <= MAX_VALID_F32) {
                atomicAdd(&shist[bank][score_to_bin(u)], 1);
            }
        }
    } else {
        for (int32_t i = tid; i < n_lim; i += BLOCK) {
            uint32_t u = __float_as_uint(row_s[i] + 0.0f);
            if (u <= MAX_VALID_F32) {
                atomicAdd(&shist[bank][score_to_bin(u)], 1);
            }
        }
    }
    __syncthreads();

    int32_t my_h = shist[0][tid] + shist[1][tid] + shist[2][tid] + shist[3][tid];
    int32_t le = 0, tot = 0;
    block_prefix_256(my_h, tid, lane, warp, warp_sums, le, tot);

    const int32_t gt = tot - le;
    const int32_t ge = gt + my_h;
    if (tid == 0) {
        s_gt_cur = 0;
        s_eq_cur = 0;
        s_c_cur = 0;
        s_bstar = 0;
        s_gtstar = 0;
        s_cntstar = 0;
    }
    __syncthreads();
    if (tot > K_TAKE && gt < K_TAKE && ge >= K_TAKE) {
        s_bstar = tid;
        s_gtstar = gt;
        s_cntstar = my_h;
    }
    __syncthreads();

    // Path 0: tot <= K_TAKE -> emit all valid elements
    if (tot <= K_TAKE) {
        if (tid == 0) out_nv[out_row] = tot;
        if (tot == 0) return;
        const int32_t n_lim_pad = ((n_lim + BLOCK - 1) / BLOCK) * BLOCK;
        for (int32_t i = tid; i < n_lim_pad; i += BLOCK) {
            bool valid = false;
            if (i < n_lim) {
                uint32_t u = __float_as_uint(row_s[i] + 0.0f);
                valid = (u <= MAX_VALID_F32);
            }
            uint32_t m = __ballot_sync(0xffffffffu, valid);
            if (m) {
                int first_l = __ffs(m) - 1;
                int32_t base = 0;
                if (lane == first_l) base = atomicAdd(&s_gt_cur, __popc(m));
                base = __shfl_sync(0xffffffffu, base, first_l);
                if (valid) {
                    int32_t pos = base + __popc(m & lane_lt_mask);
                    if (pos < tot) write_out(pos, i);
                }
            }
        }
        finalize_sorted_out(tot);
        return;
    }

    if (tid == 0) out_nv[out_row] = K_TAKE;
    const int32_t b_star = s_bstar;
    const int32_t gt_star = s_gtstar;
    const int32_t cnt_star = s_cntstar;
    const int32_t rem = K_TAKE - gt_star;
    const bool in_fine = (b_star >= 1 && b_star <= 248);
    const bool emit_all_star = (rem == cnt_star);

    // Path 1 / 2 / 3: Fast 2-scan with SMEM (<=1024) or global (<=CAND_CAP) candidate refinement
    if (emit_all_star || (in_fine && cnt_star <= CAND_CAP)) {
        const bool use_smem_cand = (!emit_all_star) && (cnt_star <= SMEM_CAND_CAP);
        int32_t* __restrict__ row_cv = cand_val + row * c_sq;
        int32_t* __restrict__ row_ci = cand_idx + row * c_sq;
        const uint32_t q_star = static_cast<uint32_t>(b_star + (LO_Q - 1));

        auto emit_elem = [&](bool is_gt, bool is_c, uint32_t u, int32_t idx) __attribute__((always_inline)) {
            uint32_t mg = __ballot_sync(0xffffffffu, is_gt);
            if (mg) {
                int first_l = __ffs(mg) - 1;
                int32_t base = 0;
                if (lane == first_l) base = atomicAdd(&s_gt_cur, __popc(mg));
                base = __shfl_sync(0xffffffffu, base, first_l);
                if (is_gt) {
                    int32_t pos = base + __popc(mg & lane_lt_mask);
                    if (pos < K_TAKE) write_out(pos, idx);
                }
            }
            if (!emit_all_star) {
                uint32_t mc = __ballot_sync(0xffffffffu, is_c);
                if (mc) {
                    int first_l = __ffs(mc) - 1;
                    int32_t base = 0;
                    if (lane == first_l) base = atomicAdd(&s_c_cur, __popc(mc));
                    base = __shfl_sync(0xffffffffu, base, first_l);
                    if (is_c) {
                        int32_t p = base + __popc(mc & lane_lt_mask);
                        uint32_t lo20 = u & 0xFFFFFu;
                        if (use_smem_cand) {
                            if (p < SMEM_CAND_CAP) {
                                s_cv[p] = lo20;
                                s_ci[p] = idx;
                            }
                        } else if (p < CAND_CAP) {
                            row_cv[p] = static_cast<int32_t>(lo20);
                            row_ci[p] = idx;
                        }
                    }
                }
            }
        };

        if (aligned16) {
            const int32_t n_vec_pad = ((n_vec + BLOCK - 1) / BLOCK) * BLOCK;
            for (int32_t i = tid; i < n_vec_pad; i += BLOCK) {
                bool inb = (i < n_vec);
                float4 v4 = inb ? __ldcs(&row_s4[i]) : make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
                float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                int32_t base_idx = i << 2;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bool is_gt = false, is_c = false;
                    uint32_t u = 0;
                    if (inb) {
                        u = __float_as_uint(vals[j] + 0.0f);
                        if (u <= MAX_VALID_F32) {
                            if (in_fine) {
                                uint32_t q11 = u >> 20;
                                is_gt = emit_all_star ? (q11 >= q_star) : (q11 > q_star);
                                is_c = (!emit_all_star) && (q11 == q_star);
                            } else {
                                is_gt = (score_to_bin(u) >= b_star);
                            }
                        }
                    }
                    emit_elem(is_gt, is_c, u, base_idx + j);
                }
            }
            // Tail (<= 3 elements)
            {
                int32_t idx = tail_base + tid;
                bool is_gt = false, is_c = false;
                uint32_t u = 0;
                if (idx < n_lim) {
                    u = __float_as_uint(row_s[idx] + 0.0f);
                    if (u <= MAX_VALID_F32) {
                        if (in_fine) {
                            uint32_t q11 = u >> 20;
                            is_gt = emit_all_star ? (q11 >= q_star) : (q11 > q_star);
                            is_c = (!emit_all_star) && (q11 == q_star);
                        } else {
                            is_gt = (score_to_bin(u) >= b_star);
                        }
                    }
                }
                emit_elem(is_gt, is_c, u, idx);
            }
        } else {
            const int32_t n_lim_pad = ((n_lim + BLOCK - 1) / BLOCK) * BLOCK;
            for (int32_t i = tid; i < n_lim_pad; i += BLOCK) {
                bool is_gt = false, is_c = false;
                uint32_t u = 0;
                if (i < n_lim) {
                    u = __float_as_uint(row_s[i] + 0.0f);
                    if (u <= MAX_VALID_F32) {
                        if (in_fine) {
                            uint32_t q11 = u >> 20;
                            is_gt = emit_all_star ? (q11 >= q_star) : (q11 > q_star);
                            is_c = (!emit_all_star) && (q11 == q_star);
                        } else {
                            is_gt = (score_to_bin(u) >= b_star);
                        }
                    }
                }
                emit_elem(is_gt, is_c, u, i);
            }
        }
        __syncthreads();
        if (emit_all_star) {
            finalize_sorted_out(K_TAKE);
            return;
        }

        // Refine remaining 20 bits (8 + 8 + 4) inside SMEM or global cand buffer
        const int32_t n_cand = min(s_c_cur, use_smem_cand ? SMEM_CAND_CAP : CAND_CAP);
        uint32_t prefix20 = 0;
        int32_t c_gt_tot = 0;
        int32_t c_rem = rem;
        uint32_t thresh20 = 0;
        bool ge_mode20 = false;
        int32_t eq_rem20 = 0;
        bool c_done = false;

        for (int cp = 0; cp < 3; ++cp) {
            if (c_done) break;
            const int shift = (cp == 0) ? 12 : ((cp == 1) ? 4 : 0);
            const int hi_shift = (cp == 0) ? 20 : ((cp == 1) ? 12 : 4);
            const uint32_t bmask = (cp < 2) ? 0xFFu : 0xFu;
            #pragma unroll
            for (int b = 0; b < NBANKS; ++b) shist[b][tid] = 0;
            __syncthreads();

            for (int32_t c0 = tid; c0 < n_cand; c0 += BLOCK) {
                uint32_t uv = use_smem_cand ? s_cv[c0] : static_cast<uint32_t>(row_cv[c0]);
                bool act = (cp == 0) ? true : ((uv >> hi_shift) == (prefix20 >> hi_shift));
                if (act) atomicAdd(&shist[bank][(uv >> shift) & bmask], 1);
            }
            __syncthreads();

            int32_t mh = shist[0][tid] + shist[1][tid] + shist[2][tid] + shist[3][tid];
            int32_t lec = 0, tc = 0;
            block_prefix_256(mh, tid, lane, warp, warp_sums, lec, tc);
            int32_t gtc = tc - lec;
            int32_t gec = gtc + mh;
            if (tid == 0) {
                s_bstar = 0;
                s_gtstar = 0;
                s_cntstar = 0;
            }
            __syncthreads();
            if (gtc < c_rem && gec >= c_rem) {
                s_bstar = tid;
                s_gtstar = gtc;
                s_cntstar = mh;
            }
            __syncthreads();
            int32_t bc = s_bstar;
            int32_t g_cnt = s_gtstar;
            int32_t c_cnt = s_cntstar;
            c_gt_tot += g_cnt;
            c_rem -= g_cnt;
            prefix20 |= (static_cast<uint32_t>(bc) << shift);
            if (c_rem == c_cnt) {
                thresh20 = prefix20;
                ge_mode20 = true;
                c_gt_tot = rem;
                eq_rem20 = 0;
                c_done = true;
            } else if (cp == 2) {
                thresh20 = prefix20;
                eq_rem20 = c_rem;
                c_done = true;
            }
        }

        if (tid == 0) {
            s_gt_cur = gt_star;
        }
        __syncthreads();

        const int32_t n_cand_pad = ((n_cand + BLOCK - 1) / BLOCK) * BLOCK;
        for (int32_t c0 = tid; c0 < n_cand_pad; c0 += BLOCK) {
            bool is_g = false;
            int32_t ci = 0;
            if (c0 < n_cand) {
                uint32_t uv = use_smem_cand ? s_cv[c0] : static_cast<uint32_t>(row_cv[c0]);
                ci = use_smem_cand ? s_ci[c0] : row_ci[c0];
                is_g = ge_mode20 ? (uv >= thresh20) : (uv > thresh20);
            }
            uint32_t mg = __ballot_sync(0xffffffffu, is_g);
            if (mg) {
                int first_l = __ffs(mg) - 1;
                int32_t base = 0;
                if (lane == first_l) base = atomicAdd(&s_gt_cur, __popc(mg));
                base = __shfl_sync(0xffffffffu, base, first_l);
                if (is_g) {
                    int32_t pos = base + __popc(mg & lane_lt_mask);
                    if (pos < K_TAKE) write_out(pos, ci);
                }
            }
        }
        if (eq_rem20 > 0) {
            // Deterministic lowest-index-first tie breaking matching torch.topk & Triton.
            __syncthreads();
            const uint32_t full_thresh = (q_star << 20) | thresh20;
            int32_t eq_base = gt_star + c_gt_tot;
            const int32_t n_lim_pad = ((n_lim + BLOCK - 1) / BLOCK) * BLOCK;
            for (int32_t i = tid; i < n_lim_pad; i += BLOCK) {
                if (eq_base >= K_TAKE) break;
                bool is_e = false;
                if (i < n_lim) {
                    uint32_t u = __float_as_uint(row_s[i] + 0.0f);
                    is_e = (u <= MAX_VALID_F32) && (u == full_thresh);
                }
                int32_t eq_le = 0, eq_tot = 0;
                block_prefix_256(is_e ? 1 : 0, tid, lane, warp, warp_sums, eq_le, eq_tot);
                if (is_e) {
                    int32_t pos = eq_base + (eq_le - 1);
                    if (pos < K_TAKE) write_out(pos, i);
                }
                eq_base += eq_tot;
            }
        }
        finalize_sorted_out(K_TAKE);
        return;
    }

    // Path 4: General exact 4-pass 256-bin radix fallback (handles bin 0, bin 249, >CAND_CAP, 100% ties)
    uint32_t prefix = 0;
    int32_t f_rem = K_TAKE;
    int32_t f_gt = 0;
    uint32_t thresh = 0;
    bool ge_mode = false;
    int32_t eq_rem = 0;
    bool done = false;

    for (int p = 0; p < 4; ++p) {
        if (done) break;
        const int shift = 24 - 8 * p;
        const int hi_s = shift + 8;
        #pragma unroll
        for (int b = 0; b < NBANKS; ++b) shist[b][tid] = 0;
        __syncthreads();

        if (aligned16) {
            for (int32_t i = tid; i < n_vec; i += BLOCK) {
                float4 v4 = __ldcs(&row_s4[i]);
                float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u = __float_as_uint(vals[j] + 0.0f);
                    if (u <= MAX_VALID_F32 && (p == 0 || ((u >> hi_s) == (prefix >> hi_s)))) {
                        atomicAdd(&shist[bank][(u >> shift) & 0xFFu], 1);
                    }
                }
            }
            if (tail_base + tid < n_lim) {
                uint32_t u = __float_as_uint(row_s[tail_base + tid] + 0.0f);
                if (u <= MAX_VALID_F32 && (p == 0 || ((u >> hi_s) == (prefix >> hi_s)))) {
                    atomicAdd(&shist[bank][(u >> shift) & 0xFFu], 1);
                }
            }
        } else {
            for (int32_t i = tid; i < n_lim; i += BLOCK) {
                uint32_t u = __float_as_uint(row_s[i] + 0.0f);
                if (u <= MAX_VALID_F32 && (p == 0 || ((u >> hi_s) == (prefix >> hi_s)))) {
                    atomicAdd(&shist[bank][(u >> shift) & 0xFFu], 1);
                }
            }
        }
        __syncthreads();

        int32_t mf = shist[0][tid] + shist[1][tid] + shist[2][tid] + shist[3][tid];
        int32_t lef = 0, tf = 0;
        block_prefix_256(mf, tid, lane, warp, warp_sums, lef, tf);
        int32_t gtf = tf - lef;
        int32_t gef = gtf + mf;
        if (tid == 0) {
            s_bstar = 0;
            s_gtstar = 0;
            s_cntstar = 0;
        }
        __syncthreads();
        if (gtf < f_rem && gef >= f_rem) {
            s_bstar = tid;
            s_gtstar = gtf;
            s_cntstar = mf;
        }
        __syncthreads();
        int32_t bsf = s_bstar;
        int32_t gtsf = s_gtstar;
        int32_t cntsf = s_cntstar;
        f_gt += gtsf;
        f_rem -= gtsf;
        prefix |= (static_cast<uint32_t>(bsf) << shift);
        if (f_rem == cntsf) {
            thresh = prefix;
            ge_mode = true;
            f_gt = K_TAKE;
            eq_rem = 0;
            done = true;
        } else if (p == 3) {
            thresh = prefix;
            eq_rem = f_rem;
            done = true;
        }
    }

    if (tid == 0) {
        s_gt_cur = 0;
    }
    __syncthreads();

    auto emit_fallback_gt = [&](bool is_gt, int32_t idx) __attribute__((always_inline)) {
        uint32_t mg = __ballot_sync(0xffffffffu, is_gt);
        if (mg) {
            int first_l = __ffs(mg) - 1;
            int32_t base = 0;
            if (lane == first_l) base = atomicAdd(&s_gt_cur, __popc(mg));
            base = __shfl_sync(0xffffffffu, base, first_l);
            if (is_gt) {
                int32_t pos = base + __popc(mg & lane_lt_mask);
                if (pos < f_gt) write_out(pos, idx);
            }
        }
    };

    if (f_gt > 0) {
        if (aligned16) {
            const int32_t n_vec_pad = ((n_vec + BLOCK - 1) / BLOCK) * BLOCK;
            for (int32_t i = tid; i < n_vec_pad; i += BLOCK) {
                bool inb = (i < n_vec);
                float4 v4 = inb ? __ldcs(&row_s4[i]) : make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
                float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                int32_t base_idx = i << 2;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bool is_gt = false;
                    if (inb) {
                        uint32_t u = __float_as_uint(vals[j] + 0.0f);
                        if (u <= MAX_VALID_F32) {
                            is_gt = ge_mode ? (u >= thresh) : (u > thresh);
                        }
                    }
                    emit_fallback_gt(is_gt, base_idx + j);
                }
            }
            {
                int32_t idx = tail_base + tid;
                bool is_gt = false;
                if (idx < n_lim) {
                    uint32_t u = __float_as_uint(row_s[idx] + 0.0f);
                    if (u <= MAX_VALID_F32) {
                        is_gt = ge_mode ? (u >= thresh) : (u > thresh);
                    }
                }
                emit_fallback_gt(is_gt, idx);
            }
        } else {
            const int32_t n_lim_pad = ((n_lim + BLOCK - 1) / BLOCK) * BLOCK;
            for (int32_t i = tid; i < n_lim_pad; i += BLOCK) {
                bool is_gt = false;
                if (i < n_lim) {
                    uint32_t u = __float_as_uint(row_s[i] + 0.0f);
                    if (u <= MAX_VALID_F32) {
                        is_gt = ge_mode ? (u >= thresh) : (u > thresh);
                    }
                }
                emit_fallback_gt(is_gt, i);
            }
        }
    }

    if (eq_rem > 0) {
        // Deterministic lowest-index-first tie breaking matching torch.topk & Triton.
        __syncthreads();
        int32_t eq_base = f_gt;
        const int32_t n_lim_pad = ((n_lim + BLOCK - 1) / BLOCK) * BLOCK;
        for (int32_t i = tid; i < n_lim_pad; i += BLOCK) {
            if (eq_base >= K_TAKE) break;
            bool is_e = false;
            if (i < n_lim) {
                uint32_t u = __float_as_uint(row_s[i] + 0.0f);
                is_e = (u <= MAX_VALID_F32) && (u == thresh);
            }
            int32_t eq_le = 0, eq_tot = 0;
            block_prefix_256(is_e ? 1 : 0, tid, lane, warp, warp_sums, eq_le, eq_tot);
            if (is_e) {
                int32_t pos = eq_base + (eq_le - 1);
                if (pos < K_TAKE) write_out(pos, i);
            }
            eq_base += eq_tot;
        }
    }
    finalize_sorted_out(K_TAKE);
}

} // namespace

void qsa_radix_topk_cuda(
    torch::Tensor scores,
    torch::Tensor vis,
    torch::Tensor out_idx,
    torch::Tensor out_nv,
    torch::Tensor cand_val,
    torch::Tensor cand_idx,
    torch::Tensor row_map,
    int64_t n_keys,
    int64_t k_take,
    int64_t cand_cap,
    bool has_row_map,
    bool blk_is_u16,
    bool has_vis
) {
    int32_t q_len = static_cast<int32_t>(scores.size(0));
    if (q_len == 0) return;
    TORCH_CHECK(scores.stride(1) == 1, "scores last dim must be contiguous");
    TORCH_CHECK(out_idx.stride(1) == 1, "out_idx last dim must be contiguous");
    TORCH_CHECK(cand_val.stride(1) == 1 && cand_idx.stride(1) == 1, "cand buffers must be contiguous");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const float* s_ptr = scores.data_ptr<float>();
    const int32_t* v_ptr = has_vis ? vis.data_ptr<int32_t>() : nullptr;
    void* o_ptr = out_idx.data_ptr();
    int32_t* nv_ptr = out_nv.data_ptr<int32_t>();
    int32_t* cv_ptr = cand_val.data_ptr<int32_t>();
    int32_t* ci_ptr = cand_idx.data_ptr<int32_t>();
    const int64_t* rm_ptr = has_row_map ? row_map.data_ptr<int64_t>() : nullptr;
    int64_t s_sq = scores.stride(0);
    int64_t o_sq = out_idx.stride(0);
    int64_t c_sq = cand_val.stride(0);

    #define LAUNCH_RADIX(HRM, U16, HV) \
        qsa_radix_topk_cuda_kernel<HRM, U16, HV><<<q_len, BLOCK, 0, stream>>>( \
            s_ptr, v_ptr, o_ptr, nv_ptr, cv_ptr, ci_ptr, rm_ptr, \
            q_len, static_cast<int32_t>(n_keys), static_cast<int32_t>(k_take), \
            static_cast<int32_t>(cand_cap), s_sq, o_sq, c_sq)

    if (has_row_map) {
        if (blk_is_u16) {
            if (has_vis) LAUNCH_RADIX(true, true, true); else LAUNCH_RADIX(true, true, false);
        } else {
            if (has_vis) LAUNCH_RADIX(true, false, true); else LAUNCH_RADIX(true, false, false);
        }
    } else {
        if (blk_is_u16) {
            if (has_vis) LAUNCH_RADIX(false, true, true); else LAUNCH_RADIX(false, true, false);
        } else {
            if (has_vis) LAUNCH_RADIX(false, false, true); else LAUNCH_RADIX(false, false, false);
        }
    }
    #undef LAUNCH_RADIX
}
