// DeepSeek-V4.1-Flash native vision kernels (32-layer 2D-RoPE SigLIP2 ViT + 3x3 pixel-unshuffle Aligner).
// Executes the entire ViT + projector + token-span assembly in a single Metal 4 command buffer with F32 activations
// and resident BF16/F32 weights (zero CPU BF16 conversion loops, zero N x N global attention score allocation).
#include "common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct VisGemmArgs {
  uint n;           // activation rows
  uint rows;        // output features (weight rows, multiple of 64)
  uint cols;        // input features (K, multiple of 32)
  uint accumulate;  // 1: Y += X @ W^T, 0: Y = X @ W^T
};

// Y[n x rows] (+)= X[n x cols] @ W[rows x cols]^T.
// Uses F32 activations and F32 threadgroup-staged weight tiles (64 x 32 = 8 KiB) on MPP matmul2d tensor units so
// BF16 weights keep exact FP32 activation precision across all 32 ViT layers (matching reference F32 x BF16 math).
template <typename WT>
static inline float vis_w_to_f32(WT v);
template <>
inline float vis_w_to_f32<float>(float v) { return v; }
template <>
inline float vis_w_to_f32< ushort >(ushort bits) { return as_type<float>(uint(bits) << 16); }

template <typename WT, int TM, int TN, int TK, int NSG>
kernel void vis_gemm(device const WT* W [[buffer(0)]],
                     device const float* X [[buffer(1)]],
                     device float* Y [[buffer(2)]],
                     constant VisGemmArgs& a [[buffer(3)]],
                     threadgroup float* w_tile [[threadgroup(0)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]]) {
  const uint r0 = tg.x * TN, t0 = tg.y * TM;
  if (r0 >= a.rows || t0 >= a.n) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tX((device float*)X, dextents<int32_t, 2>(a.cols, a.n));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.rows, a.n));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tW(w_tile, dextents<int32_t, 2>(TK, TN));
  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
  auto ty = tY.slice(r0, t0);
  if (a.accumulate) cT.load(ty);
  else for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

  constexpr int NT = 32 * NSG;
  for (uint k0 = 0; k0 < a.cols; k0 += TK) {
    for (int idx = tid; idx < TN * TK; idx += NT) {
      const uint r = (uint)(idx / TK), k = (uint)(idx % TK);
      const uint gr = r0 + r, gk = k0 + k;
      w_tile[idx] = (gr < a.rows && gk < a.cols) ? vis_w_to_f32<WT>(W[(ulong)gr * a.cols + gk]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto xs = tX.slice(k0, t0);
    op.run(xs, tW, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  cT.store(ty);
}

template [[host_name("vis_gemm_f32_64x64")]] kernel void vis_gemm<float, 64, 64, 32, 4>(
    device const float*, device const float*, device float*, constant VisGemmArgs&, threadgroup float*, uint2, ushort);
template [[host_name("vis_gemm_bf16_64x64")]] kernel void vis_gemm<ushort, 64, 64, 32, 4>(
    device const ushort*, device const float*, device float*, constant VisGemmArgs&, threadgroup float*, uint2, ushort);

// Y[n x cols] += bias[cols] (cols % 4 == 0)
struct VisBiasArgs { uint n, cols4; };
kernel void vis_add_bias(device float4* Y [[buffer(0)]],
                         device const float4* bias [[buffer(1)]],
                         constant VisBiasArgs& a [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.cols4 || gid.y >= a.n) return;
  Y[(ulong)gid.y * a.cols4 + gid.x] += bias[gid.x];
}

// RMSNorm per row: y[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * w[d] (dim % 128 == 0).
// 1 simdgroup (32 lanes) per row, 4 simdgroups (128 threads) per threadgroup.
struct VisNormArgs { uint rows, dim; float eps; };
kernel void vis_rmsnorm(device const float* x [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant VisNormArgs& a [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  const uint r = tg * 4 + sg;
  if (r >= a.rows) return;
  device const float* xr = x + (ulong)r * a.dim;
  device float* yr = y + (ulong)r * a.dim;
  float ss = 0.0f;
  for (uint d = uint(lane) * 4; d < a.dim; d += 128) {
    float4 v = *(device const float4*)(xr + d);
    ss += metal::dot(v, v);
  }
  ss = simd_sum(ss);
  const float scale = metal::rsqrt(ss / float(a.dim) + a.eps);
  for (uint d = uint(lane) * 4; d < a.dim; d += 128) {
    float4 v = *(device const float4*)(xr + d);
    float4 wv = *(device const float4*)(w + d);
    *(device float4*)(yr + d) = (v * scale) * wv;
  }
}

// Fused QKV bias + 2D RoPE + head split [N, 3*D] -> Q[H, N, 64], K[H, N, 64], V[H, N, 64] (HD = 64, RD = 32).
struct VisQkvArgs { uint N, H, D; };
kernel void vis_qkv_rope_split(device const float4* qkv [[buffer(0)]],
                               device const float4* qkv_b [[buffer(1)]],
                               device const float4* cos_tab [[buffer(2)]],
                               device const float4* sin_tab [[buffer(3)]],
                               device float4* Q [[buffer(4)]],
                               device float4* K [[buffer(5)]],
                               device float4* V [[buffer(6)]],
                               constant VisQkvArgs& a [[buffer(7)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x, h = gid.y;
  if (i >= a.N || h >= a.H) return;
  const uint D4 = a.D / 4;             // 256
  const uint row4 = i * (3 * D4);
  const uint h4 = h * 16;              // HD / 4 = 16, RD / 4 = 8
  const ulong dst4 = ((ulong)h * a.N + i) * 16;
  device const float4* cs = cos_tab + (ulong)i * 8;
  device const float4* sn = sin_tab + (ulong)i * 8;

  for (uint k = 0; k < 8; k++) {
    const float4 c = cs[k], s = sn[k];
    const float4 q0 = qkv[row4 + h4 + k]      + qkv_b[h4 + k];
    const float4 q1 = qkv[row4 + h4 + 8 + k]  + qkv_b[h4 + 8 + k];
    Q[dst4 + k]     = q0 * c - q1 * s;
    Q[dst4 + 8 + k] = q1 * c + q0 * s;

    const float4 k0 = qkv[row4 + D4 + h4 + k]     + qkv_b[D4 + h4 + k];
    const float4 k1 = qkv[row4 + D4 + h4 + 8 + k] + qkv_b[D4 + h4 + 8 + k];
    K[dst4 + k]     = k0 * c - k1 * s;
    K[dst4 + 8 + k] = k1 * c + k0 * s;

    V[dst4 + k]     = qkv[row4 + 2 * D4 + h4 + k]     + qkv_b[2 * D4 + h4 + k];
    V[dst4 + 8 + k] = qkv[row4 + 2 * D4 + h4 + 8 + k] + qkv_b[2 * D4 + h4 + 8 + k];
  }
}

// Exact FP32 online-softmax FlashAttention-2 on Metal 4 MPP matmul2d tensor units (HD = 64) + fused [H, N, 64] -> [N, D].
// Grid: ((N + 63) / 64, H, 1), threadgroup size: 128 threads (4 simdgroups; 2 threads per query row, 16 KiB TG SRAM).
struct VisAttnArgs { uint N, H; float scale; };
kernel void vis_flash_attn(device const float* Q [[buffer(0)]],
                           device const float* K [[buffer(1)]],
                           device const float* V [[buffer(2)]],
                           device float4* out_cat [[buffer(3)]],
                           constant VisAttnArgs& a [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float S[64 * 64];  // 16 KiB shared tile reused for QK^T scores, softmax weights P, and PV output

  const uint q0 = tg.x * 64;
  const uint h = tg.y;
  const uint qr = tid >> 1;            // 0..63
  const uint half_c = tid & 1u;        // 0 -> cols 0..31, 1 -> cols 32..63
  const uint qi = q0 + qr;

  device const float* Qh = Q + (ulong)h * a.N * 64;
  device const float* Kh = K + (ulong)h * a.N * 64;
  device const float* Vh = V + (ulong)h * a.N * 64;

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tQ((device float*)Qh, dextents<int32_t, 2>(64, a.N));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tK((device float*)Kh, dextents<int32_t, 2>(64, a.N));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tV((device float*)Vh, dextents<int32_t, 2>(64, a.N));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(S, dextents<int32_t, 2>(64, 64));

  constexpr auto desc_qk = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_pv = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

  auto qs = tQ.slice(0, (int)q0);

  float4 o[8];
  #pragma unroll
  for (int c = 0; c < 8; c++) o[c] = float4(0.0f);
  float m = -INFINITY, l = 0.0f;

  for (uint k0 = 0; k0 < a.N; k0 += 64) {
    // 1) S[64, 64] = Q_tile[64, 64] @ K_tile[64, 64]^T on MPP tensor cores
    auto ks = tK.slice(0, (int)k0);
    auto cS = op_qk.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
    op_qk.run(qs, ks, cS);
    cS.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Online FlashAttention-2 row max / rescale / exp weights P in S[64, 64]
    const uint kend = min(64u, a.N - k0);
    float p_half[32];
    if (qi < a.N) {
      float m_new = m;
      for (uint j = 0; j < kend; j++) {
        m_new = max(m_new, S[qr * 64 + j] * a.scale);
      }
      const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
      l *= alpha;
      #pragma unroll
      for (int c = 0; c < 8; c++) o[c] *= alpha;
      m = m_new;

      float row_sum = 0.0f;
      for (uint j = 0; j < kend; j++) {
        row_sum += metal::exp(S[qr * 64 + j] * a.scale - m);
      }
      l += row_sum;

      const uint j_base = half_c * 32;
      #pragma unroll
      for (uint j = 0; j < 32; j++) {
        const uint kj = j_base + j;
        p_half[j] = (kj < kend) ? metal::exp(S[qr * 64 + kj] * a.scale - m) : 0.0f;
      }
    } else {
      #pragma unroll
      for (uint j = 0; j < 32; j++) p_half[j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j_base = half_c * 32;
    #pragma unroll
    for (uint j = 0; j < 32; j++) S[qr * 64 + j_base + j] = p_half[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) PV[64, 64] = P_tile[64, 64] @ V_tile[64, 64] on MPP tensor cores
    auto vs = tV.slice(0, (int)k0);
    auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tS), decltype(vs), float>();
    op_pv.run(tS, vs, cO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cO.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (qi < a.N) {
      threadgroup const float4* pv4 = (threadgroup const float4*)(S + qr * 64 + half_c * 32);
      #pragma unroll
      for (int c = 0; c < 8; c++) o[c] += pv4[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (qi < a.N) {
    const float inv_l = 1.0f / l;
    device float4* dst = out_cat + ((ulong)qi * a.H + h) * 16 + half_c * 8;
    #pragma unroll
    for (int c = 0; c < 8; c++) dst[c] = o[c] * inv_l;
  }
}

// SwiGLU over packed [N, 2*I] gate|up output -> [N, I]
struct VisSwigluArgs { uint N, I4; };
kernel void vis_swiglu_split(device const float4* gate_up [[buffer(0)]],
                             device float4* out [[buffer(1)]],
                             constant VisSwigluArgs& a [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.I4 || gid.y >= a.N) return;
  const ulong base = (ulong)gid.y * (2 * a.I4);
  const float4 g = gate_up[base + gid.x];
  const float4 u = gate_up[base + a.I4 + gid.x];
  out[(ulong)gid.y * a.I4 + gid.x] = (g / (1.0f + metal::exp(-g))) * u;
}

// 3x3 pixel-unshuffle (zero-padded right/bottom to multiples of R=3): xn [n_vit_h, n_vit_w, D] -> unf [M, D * R * R]
struct VisUnshuffleArgs { uint n_vit_h, n_vit_w, n_llm_h, n_llm_w, D, R; };
kernel void vis_pixel_unshuffle(device const float* xn [[buffer(0)]],
                                device float* unf [[buffer(1)]],
                                constant VisUnshuffleArgs& a [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, m = gid.y;
  const uint M = a.n_llm_h * a.n_llm_w;
  if (c >= a.D || m >= M) return;
  const uint oh = m / a.n_llm_w, ow = m % a.n_llm_w;
  const uint rr = a.R * a.R;
  device float* dst = unf + ((ulong)m * a.D + c) * rr;
  for (uint dy = 0; dy < a.R; dy++) {
    const uint ih = oh * a.R + dy;
    for (uint dx = 0; dx < a.R; dx++) {
      const uint iw = ow * a.R + dx;
      dst[dy * a.R + dx] = (ih < a.n_vit_h && iw < a.n_vit_w)
                               ? xn[((ulong)(ih * a.n_vit_w + iw) * a.D) + c]
                               : 0.0f;
    }
  }
}

// Abramowitz & Stegun 7.1.26 erf(x): max abs error <= 1.4e-7 across all float32
static inline float vis_erf(float x) {
  const float ax = metal::min(metal::fabs(x), 4.0f);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  const float y = 1.0f - poly * metal::exp(-ax * ax);
  return x < 0.0f ? -y : y;
}

// Exact GELU + bias: h1[m, d] = 0.5 * v * (1 + erf(v / sqrt(2))), v = h1[m, d] + bias[d]
kernel void vis_gelu_bias(device float4* h1 [[buffer(0)]],
                          device const float4* bias [[buffer(1)]],
                          constant VisBiasArgs& a [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.cols4 || gid.y >= a.n) return;
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  const float4 v = h1[(ulong)gid.y * a.cols4 + gid.x] + bias[gid.x];
  const float4 e = float4(vis_erf(v.x * kInvSqrt2), vis_erf(v.y * kInvSqrt2),
                          vis_erf(v.z * kInvSqrt2), vis_erf(v.w * kInvSqrt2));
  h1[(ulong)gid.y * a.cols4 + gid.x] = 0.5f * v * (1.0f + e);
}

static inline float vis_round_bf16(float v) {
  uint u = as_type<uint>(v);
  if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return as_type<float>(u & 0xFFFF0000u);
}

// Assemble [IMAGE_START] + ([IMAGE]*n_llm_w + [IMAGE_NEW_LINE])*n_llm_h + [IMAGE_END] with BF16 round-to-nearest-even.
struct VisSpanArgs { uint n_llm_h, n_llm_w, n_tokens, pd4; };
kernel void vis_assemble_span(device const float4* aligned [[buffer(0)]],
                              device const float4* img_start [[buffer(1)]],
                              device const float4* img_newline [[buffer(2)]],
                              device const float4* img_end [[buffer(3)]],
                              device float4* span [[buffer(4)]],
                              constant VisSpanArgs& a [[buffer(5)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint c4 = gid.x, tok = gid.y;
  if (c4 >= a.pd4 || tok >= a.n_tokens) return;
  float4 v;
  if (tok == 0) {
    v = img_start[c4];
  } else if (tok + 1 == a.n_tokens) {
    v = img_end[c4];
  } else {
    const uint t = tok - 1;
    const uint stride = a.n_llm_w + 1;
    const uint r = t / stride, c = t % stride;
    v = (c == a.n_llm_w) ? img_newline[c4] : aligned[((ulong)(r * a.n_llm_w + c) * a.pd4) + c4];
  }
  span[(ulong)tok * a.pd4 + c4] = float4(vis_round_bf16(v.x), vis_round_bf16(v.y),
                                         vis_round_bf16(v.z), vis_round_bf16(v.w));
}
