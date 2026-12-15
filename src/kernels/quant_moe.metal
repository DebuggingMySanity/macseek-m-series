// Fused MoE decode (one token), decoupled into routed-only and shared-only kernels so adding a routed or shared
// quant type is O(1) instead of R x S Cartesian instantiation.
//   q_moe_gu_[t_]r_<QR>_r<NR>  : routed experts gate+up+SwiGLU -> h[0..n_routed)[inter]
//   q_moe_gu_s_<QS>_r<NR>      : shared expert gate+up+SwiGLU  -> h[n_routed][inter] (weight 1)
//   q_moe_down_[t_]r_<QR>_r<NR>: y += sum_{e < n_routed} down_e . h[e]
//   q_moe_down_s_<QS>_r<NR>    : y += down_shared . h[n_routed]
#include "quant_blocks.h"

struct QMoeArgs {
  uint n_routed;     // routed experts (0..6)
  uint has_shared;   // 1 if the shared expert is present (also indexes shared row in h)
  uint dim;          // 5120 (gate/up cols, down rows)
  uint inter;        // 2304 (gate/up rows, down cols)
  uint rb_gu_r, rb_d_r, rb_gu_s, rb_d_s;  // row bytes: routed gate/up, routed down, shared gate/up, shared down
  uint ksplit;       // simdgroups splitting K per threadgroup
  uint tiles;        // threadgroups per expert (q_moe_gu)
  uint overwrite;    // 1: y[row] = acc[r] instead of y[row] += acc[r] (eliminates fill0(sub) before shared down)
  uint pad;
};

template <typename T>
static inline T q_pick6(uint e, T a0, T a1, T a2, T a3, T a4, T a5) {
  return e == 0 ? a0 : e == 1 ? a1 : e == 2 ? a2 : e == 3 ? a3 : e == 4 ? a4 : a5;
}

static inline float q_swiglu(float g, float u, float w) {
  g = min(g, 10.f);
  u = clamp(u, -10.f, 10.f);
  return g / (1.f + exp(-g)) * u * w;
}

template <typename Q, int NR>
static inline void q_gu_rows(device const uchar* G, device const uchar* U, uint row_bytes, uint rows, uint row0,
                             device const float* x, uint cols, ushort kk, ushort ks, ushort lane,
                             thread float* ag, thread float* au) {
  constexpr ushort BPI = 32 / Q::LPB;
  const ushort sub = lane % Q::LPB, slot = lane / Q::LPB;
  const uint nb = cols / Q::QK;
  for (int r = 0; r < NR; r++) { ag[r] = 0.f; au[r] = 0.f; }
  for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
    float4 xr[Q::X4];
    Q::load_x(x + ib * Q::QK, sub, xr);
    for (int r = 0; r < NR; r++) {
      const ulong off = (ulong)min(row0 + r, rows - 1) * row_bytes + ib * Q::BB;
      ag[r] += Q::dot(G + off, sub, xr);
      au[r] += Q::dot(U + off, sub, xr);
    }
  }
  for (int r = 0; r < NR; r++) { ag[r] = simd_sum(ag[r]); au[r] = simd_sum(au[r]); }
}

template <int NR>
static inline void q_gu_epilogue(thread float* ag, thread float* au, float w, uint row0, uint inter,
                                 device float* h_row, threadgroup float* red, ushort rs, ushort kk, ushort ks,
                                 ushort lane) {
  if (ks > 1) {
    if (lane == 0) for (int r = 0; r < NR; r++) {
      red[((rs * NR + r) * 2 + 0) * ks + kk] = ag[r];
      red[((rs * NR + r) * 2 + 1) * ks + kk] = au[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk != 0) return;
    for (int r = 0; r < NR; r++) {
      float sg_ = 0, su = 0;
      for (ushort k = 0; k < ks; k++) {
        sg_ += red[((rs * NR + r) * 2) * ks + k];
        su += red[((rs * NR + r) * 2 + 1) * ks + k];
      }
      ag[r] = sg_; au[r] = su;
    }
  }
  if (lane == 0) {
    for (int r = 0; r < NR; r++) {
      const uint row = row0 + r;
      if (row < inter) h_row[row] = q_swiglu(ag[r], au[r], w);
    }
  }
}

template <int NR>
static inline void q_down_epilogue(thread float* acc, uint row0, uint dim, device float* y, threadgroup float* red,
                                   ushort rs, ushort kk, ushort ks, ushort lane, bool overwrite = false) {
  for (int r = 0; r < NR; r++) acc[r] = simd_sum(acc[r]);
  if (ks > 1) {
    if (lane == 0) for (int r = 0; r < NR; r++) red[(rs * NR + r) * ks + kk] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk != 0) return;
    for (int r = 0; r < NR; r++) {
      float s = 0;
      for (ushort k = 0; k < ks; k++) s += red[(rs * NR + r) * ks + k];
      acc[r] = s;
    }
  }
  if (lane == 0)
    for (int r = 0; r < NR; r++) {
      const uint row = row0 + r;
      if (row < dim) {
        if (overwrite) y[row] = acc[r];
        else y[row] += acc[r];
      }
    }
}

// ---------------- slot-bound routed kernels ----------------
template <typename QR, int NR>
kernel void q_moe_gu_r(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                       constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                       device const uchar* g0 [[buffer(4)]], device const uchar* g1 [[buffer(5)]],
                       device const uchar* g2 [[buffer(6)]], device const uchar* g3 [[buffer(7)]],
                       device const uchar* g4 [[buffer(8)]], device const uchar* g5 [[buffer(9)]],
                       device const uchar* u0 [[buffer(10)]], device const uchar* u1 [[buffer(11)]],
                       device const uchar* u2 [[buffer(12)]], device const uchar* u3 [[buffer(13)]],
                       device const uchar* u4 [[buffer(14)]], device const uchar* u5 [[buffer(15)]],
                       threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint e = tg / a.tiles;
  const uint row0 = ((tg % a.tiles) * rsg + rs) * NR;
  float ag[NR], au[NR];
  q_gu_rows<QR, NR>(q_pick6(e, g0, g1, g2, g3, g4, g5), q_pick6(e, u0, u1, u2, u3, u4, u5), a.rb_gu_r, a.inter, row0,
                    x, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, wts[e], row0, a.inter, h + e * a.inter, red, rs, kk, ks, lane);
}

template <typename QR, int NR>
kernel void q_moe_down_r(device const float* h [[buffer(0)]], device float* y [[buffer(1)]],
                         constant QMoeArgs& a [[buffer(2)]],
                         device const uchar* d0 [[buffer(4)]], device const uchar* d1 [[buffer(5)]],
                         device const uchar* d2 [[buffer(6)]], device const uchar* d3 [[buffer(7)]],
                         device const uchar* d4 [[buffer(8)]], device const uchar* d5 [[buffer(9)]],
                         threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  float acc[NR];
  for (int r = 0; r < NR; r++) acc[r] = 0.f;
  constexpr ushort BPI = 32 / QR::LPB;
  const ushort sub = lane % QR::LPB, slot = lane / QR::LPB;
  const uint nb = a.inter / QR::QK, nu = nb * a.n_routed;
  const uint step = ks * BPI;
  uint u = kk * BPI + slot;
  uint e = u / nb, ib = u - e * nb;
  for (; u < nu; u += step) {
    device const uchar* D = q_pick6(e, d0, d1, d2, d3, d4, d5);
    float4 xr[QR::X4];
    QR::load_x(h + e * a.inter + ib * QR::QK, sub, xr);
    for (int r = 0; r < NR; r++)
      acc[r] += QR::dot(D + (ulong)min(row0 + r, a.dim - 1) * a.rb_d_r + ib * QR::BB, sub, xr);
    ib += step;
    if (ib >= nb) { ib -= nb; e++; }
  }
  q_down_epilogue<NR>(acc, row0, a.dim, y, red, rs, kk, ks, lane, false);
}

// ---------------- pointer-table routed kernels ----------------
struct QDecPtr { device const uchar* g; device const uchar* u; device const uchar* d; };

template <typename QR, int NR>
kernel void q_moe_gu_t_r(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                         constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                         device const QDecPtr* tbl [[buffer(4)]],
                         threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint e = tg / a.tiles;
  const uint row0 = ((tg % a.tiles) * rsg + rs) * NR;
  float ag[NR], au[NR];
  q_gu_rows<QR, NR>(tbl[e].g, tbl[e].u, a.rb_gu_r, a.inter, row0, x, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, wts[e], row0, a.inter, h + e * a.inter, red, rs, kk, ks, lane);
}

template <typename QR, int NR>
kernel void q_moe_down_t_r(device const float* h [[buffer(0)]], device float* y [[buffer(1)]],
                           constant QMoeArgs& a [[buffer(2)]], device const QDecPtr* tbl [[buffer(4)]],
                           threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                           ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  float acc[NR];
  for (int r = 0; r < NR; r++) acc[r] = 0.f;
  constexpr ushort BPI = 32 / QR::LPB;
  const ushort sub = lane % QR::LPB, slot = lane / QR::LPB;
  const uint nb = a.inter / QR::QK, nu = nb * a.n_routed;
  const uint step = ks * BPI;
  uint u = kk * BPI + slot;
  uint e = u / nb, ib = u - e * nb;
  ulong roff[NR];
  for (int r = 0; r < NR; r++) roff[r] = (ulong)min(row0 + r, a.dim - 1) * a.rb_d_r;
  device const uchar* D = u < nu ? tbl[e].d : nullptr;
  for (; u < nu; u += step) {
    float4 xr[QR::X4];
    QR::load_x(h + e * a.inter + ib * QR::QK, sub, xr);
    const ulong boff = ib * QR::BB;
    for (int r = 0; r < NR; r++)
      acc[r] += QR::dot(D + roff[r] + boff, sub, xr);
    ib += step;
    if (ib >= nb) { ib -= nb; e++; if (e < a.n_routed) D = tbl[e].d; }
  }
  q_down_epilogue<NR>(acc, row0, a.dim, y, red, rs, kk, ks, lane, false);
}

// ---------------- shared-only kernels (h_shared = h + n_routed * inter) ----------------
template <typename QS, int NR>
kernel void q_moe_gu_s(device const float* x [[buffer(0)]], device float* h_s [[buffer(1)]],
                       constant QMoeArgs& a [[buffer(2)]],
                       device const uchar* gs [[buffer(3)]], device const uchar* us [[buffer(4)]],
                       threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  float ag[NR], au[NR];
  q_gu_rows<QS, NR>(gs, us, a.rb_gu_s, a.inter, row0, x, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, 1.f, row0, a.inter, h_s, red, rs, kk, ks, lane);
}

template <typename QS, int NR>
kernel void q_moe_down_s(device const float* h_s [[buffer(0)]], device float* y [[buffer(1)]],
                         constant QMoeArgs& a [[buffer(2)]], device const uchar* ds [[buffer(3)]],
                         threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  float acc[NR];
  for (int r = 0; r < NR; r++) acc[r] = 0.f;
  constexpr ushort BPI = 32 / QS::LPB;
  const ushort sub = lane % QS::LPB, slot = lane / QS::LPB;
  const uint nb = a.inter / QS::QK;
  for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
    float4 xr[QS::X4];
    QS::load_x(h_s + ib * QS::QK, sub, xr);
    for (int r = 0; r < NR; r++)
      acc[r] += QS::dot(ds + (ulong)min(row0 + r, a.dim - 1) * a.rb_d_s + ib * QS::BB, sub, xr);
  }
  q_down_epilogue<NR>(acc, row0, a.dim, y, red, rs, kk, ks, lane, a.overwrite != 0);
}

#define Q_MOE_R_INST1(QR, name, NR)                                                                                \
  template [[host_name("q_moe_gu_r_" name "_r" #NR)]] kernel void q_moe_gu_r<QR, NR>(                              \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const uchar*,            \
      device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,     \
      device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,     \
      device const uchar*, threadgroup float*, uint, ushort, ushort, ushort);                                      \
  template [[host_name("q_moe_down_r_" name "_r" #NR)]] kernel void q_moe_down_r<QR, NR>(                          \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, device const uchar*,            \
      device const uchar*, device const uchar*, device const uchar*, device const uchar*, threadgroup float*,      \
      uint, ushort, ushort, ushort);                                                                               \
  template [[host_name("q_moe_gu_t_r_" name "_r" #NR)]] kernel void q_moe_gu_t_r<QR, NR>(                          \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecPtr*,          \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_down_t_r_" name "_r" #NR)]] kernel void q_moe_down_t_r<QR, NR>(                      \
      device const float*, device float*, constant QMoeArgs&, device const QDecPtr*, threadgroup float*, uint,     \
      ushort, ushort, ushort);
#define Q_MOE_R_ALL(QR, name) Q_MOE_R_INST1(QR, name, 1) Q_MOE_R_INST1(QR, name, 2) Q_MOE_R_INST1(QR, name, 4)

Q_MOE_R_ALL(QB_IQ1S, "iq1_s")
Q_MOE_R_ALL(QB_IQ1M, "iq1_m")
Q_MOE_R_ALL(QB_IQ2XXS, "iq2_xxs")
Q_MOE_R_ALL(QB_IQ2XS, "iq2_xs")

#define Q_MOE_S_INST1(QS, name, NR)                                                                                \
  template [[host_name("q_moe_gu_s_" name "_r" #NR)]] kernel void q_moe_gu_s<QS, NR>(                              \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, device const uchar*,            \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_down_s_" name "_r" #NR)]] kernel void q_moe_down_s<QS, NR>(                          \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, threadgroup float*, uint,       \
      ushort, ushort, ushort);
#define Q_MOE_S_ALL(QS, name) Q_MOE_S_INST1(QS, name, 1) Q_MOE_S_INST1(QS, name, 2) Q_MOE_S_INST1(QS, name, 4)

Q_MOE_S_ALL(QB_Q5K, "q5_k")
Q_MOE_S_ALL(QB_Q6K, "q6_k")
Q_MOE_S_ALL(QB_Q8_0, "q8_0")
