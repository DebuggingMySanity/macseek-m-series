// Host side of the arch kernels (see arch.hpp).
#include "kernels/arch.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "core/env.hpp"

namespace ms::arch {
namespace {

struct HcParams { uint32_t n_groups, has_post, has_mixes, n_tokens; float norm_eps, hc_eps; int32_t iters; uint32_t fused, has_pre, safe_inplace, row_splits; };
struct RouterParams { uint32_t n_tokens, n_groups; float route_scale; uint32_t pad; };
struct EngramParams { uint32_t n_tokens; float eps, clamp; uint32_t pad; };
struct EmbedParams { uint32_t n_tokens, row_stride, copies, dim; };
struct SampleParams { uint32_t V, n_groups, chunk; float inv_temp; uint32_t seed_lo, seed_hi, gumbel, k; };
struct NormParams { uint32_t n_rows, dim; float eps; uint32_t has_weight, in_stride, out_stride; };

constexpr int kCounterHc = 0, kCounterRouter = 8, kCounterRows = 64;
constexpr int kHcMaxGroups = 64;
constexpr int kArgmaxGroups = 64, kTopkGroups = 32, kSampleT = 1024;

void* pso(const char* name) { return Device::get().pipeline(name); }
#define ARCH_PSO(var, name) static void* var = pso(name)

enum class HcMode { Fused = 0, Split = 1, Rows = 2 };
HcMode hc_mode() { return (HcMode)options().hc_mode; }
uint32_t hc_threads() {
  int v = options().hc_threads;
  return (v == 128 || v == 256 || v == 512 || v == 1024) ? (uint32_t)v : 512u;
}
bool hc_prefill_rows() { return options().hc_prefill_rows; }
uint32_t router_groups() {
  int v = options().router_groups;
  return (v > 0 && v <= 384 && 384 % v == 0) ? (uint32_t)v : 96u;
}

Buffer or_dummy(const Buffer& b, const Scratch& s) { return b ? b : s.dummy; }
Buffer counter(const Scratch& s, int slot) { return s.counters.sub((size_t)slot * 4, 4); }

}  // namespace

Options& options() {
  static Options o = [] {
    Options x;
    std::string m = env_str("MACSEEK_ARCH_HC", "fused");
    x.hc_mode = m == "split" ? 1 : m == "rows" ? 2 : 0;
    x.hc_threads = (int)env_int("MACSEEK_ARCH_HC_T", 512);
    std::string pf = env_str("MACSEEK_ARCH_HC_PREFILL", "mma");
    x.hc_prefill_rows = pf == "rows";
    x.hc_prefill_mma8 = pf == "mma8";
    x.router_groups = (int)env_int("MACSEEK_ARCH_ROUTER_G", 96);
    x.hc_row_splits = (int)env_int("MACSEEK_ARCH_HC_SPLITS", 1);
    return x;
  }();
  return o;
}

Scratch Scratch::create(int max_tokens, int max_rows) {
  auto& d = Device::get();
  Scratch s;
  s.max_tokens = max_tokens;
  s.max_rows = max_rows;
  s.hc_part = d.alloc(8 * kHcMaxGroups * 32 * 4, "arch.hc_part");
  s.counters = d.alloc((size_t)(kCounterRows + 2 * max_rows) * 4, "arch.counters");
  s.router_logits = d.alloc(8 * kExperts * 4, "arch.router_logits");
  s.rstd = d.alloc((size_t)max_tokens * 4, "arch.rstd");
  s.gate = d.alloc((size_t)max_tokens * 16, "arch.gate");
  size_t argmax_b = (size_t)max_rows * kArgmaxGroups * 8;
  size_t topk_b = (size_t)max_rows * kTopkGroups * (64 * 8 + 8);
  s.sample_part = d.alloc(std::max(argmax_b, topk_b), "arch.sample_part");
  s.dummy = d.alloc(256, "arch.dummy");
  return s;
}

void fill_identity_mix(float* m) {
  std::memset(m, 0, kMix * sizeof(float));
  m[0] = 1.0f;
}

void encode_hc_step(Enc& e, const HcStep& a, const Scratch& s) {
  ARCH_PSO(p_step, "arch_hc_step");
  ARCH_PSO(p_fin, "arch_hc_step_finalize");
  ARCH_PSO(p_pp, "arch_hc_post_pre_n");
  ARCH_PSO(p_mma, "arch_hc_mixes_mma");
  ARCH_PSO(p_rows, "arch_hc_mixes_rows");
  ARCH_PSO(p_mma32, "arch_hc_mixes_mma32");
  const bool has_post = (bool)a.x_sub, has_mixes = (bool)a.fn, has_pre = (bool)a.x_out;
  static const bool safe = env_int("MACSEEK_ARCH_HC_SAFE", 1) != 0;
  HcParams P{0, has_post ? 1u : 0u, has_mixes ? 1u : 0u, (uint32_t)a.n, kNormEps, kHcEps, kSinkhornIters, 1,
             has_pre ? 1u : 0u, safe ? 1u : 0u, 1u};
  const Buffer h_new = has_post ? a.h_out : a.h_in;
  HcMode mode = hc_mode();
  if ((a.n == 1 || (a.exact_verify && a.n <= 8)) && mode != HcMode::Rows) {
    ARCH_PSO(p_step_n, "arch_hc_step_n");
    const bool multi = a.n > 1;
    const uint32_t chunk = hc_threads();
    P.n_groups = kDim / chunk;
    P.fused = (multi ? 1u : (mode == HcMode::Fused ? 1u : 0u)) | (a.broadcast_mix_prev ? 2u : 0u);
    int S = a.row_splits > 0 ? a.row_splits : options().hc_row_splits;
    const bool inplace = has_post && a.h_in.buf == a.h_out.buf && a.h_in.off == a.h_out.off;
    P.safe_inplace = (safe && inplace) ? 1u : 0u;
    if (S < 1 || 24 % S != 0 || !has_mixes || inplace || (!multi && mode != HcMode::Fused)) S = 1;
    P.row_splits = (uint32_t)S;
    uint32_t T = chunk;
    if (S > 1 && has_mixes && !inplace) {
      uint32_t rows_per_split = 24u / (uint32_t)S;
      T = std::min(chunk, std::max(128u, rows_per_split * 32u));
    }
    e.set_pipeline(multi ? p_step_n : p_step);
    e.set_buffer(0, a.h_in);
    e.set_buffer(1, has_post ? a.h_out : s.dummy);
    e.set_buffer(2, or_dummy(a.x_sub, s));
    e.set_buffer(3, a.mix_prev);
    e.set_buffer(4, or_dummy(a.fn, s));
    e.set_buffer(5, or_dummy(a.scale, s));
    e.set_buffer(6, or_dummy(a.base, s));
    e.set_buffer(7, or_dummy(a.norm_w, s));
    e.set_buffer(8, or_dummy(a.x_out, s));
    e.set_buffer(9, or_dummy(a.mix_out, s));
    e.set_buffer(10, s.hc_part);
    e.set_buffer(11, counter(s, kCounterHc));
    e.set_value(12, P);
    e.dispatch_groups(P.n_groups * P.row_splits * (multi ? (uint32_t)a.n : 1u), 1, 1, T);
    if (!multi && mode == HcMode::Split) {
      e.barrier();
      e.set_pipeline(p_fin);
      e.set_buffer(0, s.hc_part);
      e.set_buffer(1, or_dummy(a.x_out, s));
      e.set_buffer(2, or_dummy(a.norm_w, s));
      e.set_buffer(3, or_dummy(a.mix_out, s));
      e.set_buffer(4, or_dummy(a.scale, s));
      e.set_buffer(5, or_dummy(a.base, s));
      e.set_value(6, P);
      e.dispatch_groups(1, 1, 1, 256);
    }
    return;
  }
  if (a.n > s.max_tokens) { fprintf(stderr, "arch: hc_step n=%d > scratch max_tokens %d\n", a.n, s.max_tokens); abort(); }
  e.set_pipeline(p_pp);
  e.set_buffer(0, a.h_in);
  e.set_buffer(1, has_post ? a.h_out : s.dummy);
  e.set_buffer(2, or_dummy(a.x_sub, s));
  e.set_buffer(3, a.mix_prev);
  e.set_buffer(4, or_dummy(a.norm_w, s));
  e.set_buffer(5, or_dummy(a.x_out, s));
  e.set_buffer(6, s.rstd);
  e.set_value(7, P);
  e.dispatch_groups(a.n, 1, 1, 512);
  if (!has_mixes) return;
  e.barrier();
  // per-token rows kernel (n < 8 or forced), 8-token MMA (8 <= n < 32 or forced), 32-token MMA
  const int kind = hc_prefill_rows() || a.n < 8 ? 0 : (a.n < 32 || options().hc_prefill_mma8) ? 1 : 2;
  e.set_pipeline(kind == 0 ? p_rows : kind == 1 ? p_mma : p_mma32);
  e.set_buffer(0, h_new);
  e.set_buffer(1, a.fn);
  e.set_buffer(2, a.scale);
  e.set_buffer(3, a.base);
  e.set_buffer(4, s.rstd);
  e.set_buffer(5, a.mix_out);
  e.set_value(6, P);
  if (kind == 2) e.dispatch_groups((a.n + 31) / 32, 1, 1, 256);
  else if (kind == 1) e.dispatch_groups((a.n + 7) / 8, 1, 1, 128);
  else e.dispatch_groups(a.n, 1, 1, 256);
}

void encode_hc_mean(Enc& e, Buffer h, Buffer out, int n) {
  ARCH_PSO(p, "arch_hc_mean");
  uint32_t nn = n;
  e.set_pipeline(p);
  e.set_buffer(0, h);
  e.set_buffer(1, out);
  e.set_value(2, nn);
  e.dispatch_threads(n * kDim, 1, 1, 256);
}

void encode_router_fused(Enc& e, Buffer x, Buffer W, Buffer bias, Buffer ids, Buffer w, const Scratch& s, bool bf16) {
  ARCH_PSO(p_f32, "arch_router_fused");
  ARCH_PSO(p_bf16, "arch_router_fused_bf16");
  const uint32_t G = router_groups();
  RouterParams P{1, G, kRouteScale, 0};
  e.set_pipeline(bf16 ? p_bf16 : p_f32);
  e.set_buffer(0, x);
  e.set_buffer(1, W);
  e.set_buffer(2, bias);
  e.set_buffer(3, s.router_logits);
  e.set_buffer(4, ids);
  e.set_buffer(5, w);
  e.set_buffer(6, counter(s, kCounterRouter));
  e.set_value(7, P);
  uint32_t rows = kExperts / G;
  uint32_t T = std::min<uint32_t>(256, std::max<uint32_t>(32, rows * 32));
  e.dispatch_groups(G, 1, 1, T);
}

void encode_router_fused_n(Enc& e, Buffer x, Buffer W, Buffer bias, Buffer ids, Buffer w, int n, const Scratch& s, bool bf16) {
  if (n == 1) { encode_router_fused(e, x, W, bias, ids, w, s, bf16); return; }
  if (n < 1 || n > 8) { fprintf(stderr, "arch: router_fused_n n=%d out of [1..8]\n", n); abort(); }
  ARCH_PSO(p_f32_n, "arch_router_fused_f32_n");
  ARCH_PSO(p_bf16_n, "arch_router_fused_bf16_n");
  const uint32_t G = std::min<uint32_t>(48u, router_groups());  // rows >= 8 so all 8 simdgroups stay busy (T=256)
  RouterParams P{(uint32_t)n, G, kRouteScale, 0};
  e.set_pipeline(bf16 ? p_bf16_n : p_f32_n);
  e.set_buffer(0, x);
  e.set_buffer(1, W);
  e.set_buffer(2, bias);
  e.set_buffer(3, s.router_logits);
  e.set_buffer(4, ids);
  e.set_buffer(5, w);
  e.set_buffer(6, counter(s, kCounterRouter));
  e.set_value(7, P);
  e.dispatch_groups(G, 1, 1, 256);
}

void encode_router_topk(Enc& e, Buffer logits, Buffer bias, Buffer ids, Buffer w, int n) {
  ARCH_PSO(p, "arch_router_topk");
  RouterParams P{(uint32_t)n, 0, kRouteScale, 0};
  e.set_pipeline(p);
  e.set_buffer(0, logits);
  e.set_buffer(1, bias);
  e.set_buffer(2, ids);
  e.set_buffer(3, w);
  e.set_value(4, P);
  e.dispatch_groups((n + 3) / 4, 1, 1, 128);
}

void encode_router_topk_vl(Enc& e, Buffer logits, Buffer bias, Buffer bias_vl, Buffer vl_mask, Buffer ids, Buffer w, int n) {
  ARCH_PSO(p, "arch_router_topk_vl");
  RouterParams P{(uint32_t)n, 0, kRouteScale, 0};
  e.set_pipeline(p);
  e.set_buffer(0, logits);
  e.set_buffer(1, bias);
  e.set_buffer(2, bias_vl);
  e.set_buffer(3, vl_mask);
  e.set_buffer(4, ids);
  e.set_buffer(5, w);
  e.set_value(6, P);
  e.dispatch_groups((n + 3) / 4, 1, 1, 128);
}

RouteLists RouteLists::create(int max_tokens) {
  auto& d = Device::get();
  RouteLists L;
  L.max_tokens = max_tokens;
  size_t ne = (size_t)max_tokens * kTopK;
  L.counts = d.alloc(kExperts * 4, "arch.route.counts");
  L.offsets = d.alloc((kExperts + 1) * 4, "arch.route.offsets");
  L.entry = d.alloc(ne * 4, "arch.route.entry");
  L.tok = d.alloc(ne * 4, "arch.route.tok");
  L.w = d.alloc(ne * 4, "arch.route.w");
  L.slot_of = d.alloc(ne * 4, "arch.route.slot_of");
  return L;
}

void encode_route_lists(Enc& e, Buffer ids, Buffer w, int n, const RouteLists& L) {
  ARCH_PSO(p_count, "arch_route_count");
  ARCH_PSO(p_scatter, "arch_route_scatter");
  if (n > L.max_tokens) { fprintf(stderr, "arch: route_lists n=%d > max %d\n", n, L.max_tokens); abort(); }
  RouterParams P{(uint32_t)n, 0, kRouteScale, 0};
  e.set_pipeline(p_count);
  e.set_buffer(0, ids);
  e.set_buffer(1, L.counts);
  e.set_value(2, P);
  e.dispatch_groups(kExperts / 8, 1, 1, 256);
  e.barrier();
  e.set_pipeline(p_scatter);
  e.set_buffer(0, ids);
  e.set_buffer(1, w);
  e.set_buffer(2, L.counts);
  e.set_buffer(3, L.offsets);
  e.set_buffer(4, L.entry);
  e.set_buffer(5, L.tok);
  e.set_buffer(6, L.w);
  e.set_buffer(7, L.slot_of);
  e.set_value(8, P);
  e.dispatch_groups(kExperts / 8, 1, 1, 256);
}

void encode_engram_gate(Enc& e, Buffer h, Buffer kv, Buffer w, int n, const Scratch& s, Buffer gate_out, Buffer vl_mask) {
  ARCH_PSO(p, "arch_engram_gate");
  if (!gate_out && n > s.max_tokens) { fprintf(stderr, "arch: engram n=%d > scratch\n", n); abort(); }
  EngramParams P{(uint32_t)n, kNormEps, kEngramClamp, vl_mask ? 1u : 0u};
  e.set_pipeline(p);
  e.set_buffer(0, h);
  e.set_buffer(1, kv);
  e.set_buffer(2, w);
  e.set_buffer(3, gate_out ? gate_out : s.gate);
  e.set_value(4, P);
  e.set_buffer(5, vl_mask ? vl_mask : s.dummy);
  e.dispatch_groups(n, 1, 1, 1024);
}

bool engram_row_supported(int gtype) {
  return gtype == 20 || gtype == 12 || gtype == 11 || gtype == 10 || gtype == 13 || gtype == 14 || gtype == 8 ||
         gtype == 30 || gtype == 43;
}

void encode_engram_rows(Enc& e, int gtype, Buffer src, uint32_t row_stride, Buffer dst, int n_rows) {
  ARCH_PSO(p_iq4, "arch_iq4nl_rows");
  ARCH_PSO(p_q4k, "arch_q4k_rows");
  ARCH_PSO(p_q3k, "arch_q3k_rows");
  ARCH_PSO(p_q2k, "arch_q2k_rows");
  ARCH_PSO(p_q5k, "arch_q5k_rows");
  ARCH_PSO(p_q6k, "arch_q6k_rows");
  ARCH_PSO(p_q80, "arch_q8_0_rows");
  ARCH_PSO(p_bf16, "arch_bf16_rows");
  ARCH_PSO(p_fp8, "arch_f8_e4m3_rows");
  uint32_t v[2] = {(uint32_t)n_rows, row_stride};
  if (gtype == 20) {  // IQ4_NL
    e.set_pipeline(p_iq4);
    e.set_buffer(0, src); e.set_buffer(1, dst); e.set_bytes(2, v, sizeof(v));
    e.dispatch_threads(n_rows * 128, 1, 1, 128);
  } else if (gtype == 14) {  // Q6_K (64 threads/row, 4 vals/thread)
    e.set_pipeline(p_q6k);
    e.set_buffer(0, src); e.set_buffer(1, dst); e.set_bytes(2, v, sizeof(v));
    e.dispatch_threads(n_rows * 64, 1, 1, 256);
  } else if (gtype == 13 || gtype == 12 || gtype == 11 || gtype == 10 || gtype == 8 || gtype == 30 || gtype == 43) {
    void* pso = gtype == 13 ? p_q5k : gtype == 12 ? p_q4k : gtype == 11 ? p_q3k : gtype == 10 ? p_q2k :
                gtype == 8 ? p_q80 : gtype == 30 ? p_bf16 : p_fp8;
    e.set_pipeline(pso);
    e.set_buffer(0, src); e.set_buffer(1, dst); e.set_bytes(2, v, sizeof(v));
    e.dispatch_threads(n_rows * 256, 1, 1, 256);
  } else {
    fprintf(stderr, "arch: unsupported engram row type %d\n", gtype);
    abort();
  }
}

void encode_iq4nl_rows(Enc& e, Buffer src, uint32_t row_stride, Buffer dst, int n_rows) {
  encode_engram_rows(e, 20, src, row_stride, dst, n_rows);
}

bool embed_supported(int gtype) {
  return gtype == 14 || gtype == 13 || gtype == 8 || gtype == 30 || gtype == 1;
}

void encode_embed(Enc& e, int gtype, Buffer rows, uint32_t row_stride, Buffer h, int n, int copies) {
  ARCH_PSO(p_q6k, "arch_embed_q6k");
  ARCH_PSO(p_q5k, "arch_embed_q5k");
  ARCH_PSO(p_q80, "arch_embed_q8_0");
  ARCH_PSO(p_bf16, "arch_embed_bf16");
  ARCH_PSO(p_f16, "arch_embed_f16");
  EmbedParams P{(uint32_t)n, row_stride, (uint32_t)copies, (uint32_t)kDim};
  if (gtype == 14) {  // Q6_K
    e.set_pipeline(p_q6k);
    e.set_buffer(0, rows); e.set_buffer(1, h); e.set_value(2, P);
    e.dispatch_threads(n * (kDim / 256) * 64, 1, 1, 256);
  } else if (gtype == 13 || gtype == 8 || gtype == 30 || gtype == 1) {
    void* pso = gtype == 13 ? p_q5k : gtype == 8 ? p_q80 : gtype == 30 ? p_bf16 : p_f16;
    e.set_pipeline(pso);
    e.set_buffer(0, rows); e.set_buffer(1, h); e.set_value(2, P);
    e.dispatch_threads(n * kDim, 1, 1, 256);
  } else {
    fprintf(stderr, "arch: unsupported token_embd type %d\n", gtype);
    abort();
  }
}

void encode_embed_q6k(Enc& e, Buffer rows, uint32_t row_stride, Buffer h, int n, int copies) {
  encode_embed(e, 14, rows, row_stride, h, n, copies);
}

void encode_vl_embed(Enc& e, Buffer h, Buffer vl_emb, Buffer vl_pos, int n_vl, int copies) {
  if (n_vl <= 0) return;
  ARCH_PSO(p, "arch_vl_embed");
  struct { uint32_t n_vl, copies, dim, pad; } P{(uint32_t)n_vl, (uint32_t)copies, (uint32_t)kDim, 0};
  e.set_pipeline(p);
  e.set_buffer(0, h);
  e.set_buffer(1, vl_emb);
  e.set_buffer(2, vl_pos);
  e.set_value(3, P);
  e.dispatch_threads((size_t)n_vl * kDim, 1, 1, 256);
}

void encode_argmax(Enc& e, Buffer logits, int rows, int V, Buffer out_idx, Buffer out_val, const Scratch& s,
                   float temperature, uint64_t seed) {
  ARCH_PSO(p, "arch_argmax");
  if (rows > s.max_rows) { fprintf(stderr, "arch: argmax rows=%d > scratch max_rows %d\n", rows, s.max_rows); abort(); }
  uint32_t G = kArgmaxGroups, chunk = (V + G - 1) / G;
  SampleParams P{(uint32_t)V, G, chunk, temperature > 0 ? 1.0f / temperature : 1.0f, (uint32_t)seed,
                 (uint32_t)(seed >> 32), temperature > 0 ? 1u : 0u, 0};
  e.set_pipeline(p);
  e.set_buffer(0, logits);
  e.set_buffer(1, s.sample_part);
  e.set_buffer(2, out_idx);
  e.set_buffer(3, out_val);
  e.set_buffer(4, s.counters.sub(kCounterRows * 4, (size_t)s.max_rows * 4));
  e.set_value(5, P);
  e.dispatch_groups(G, rows, 1, kSampleT);
}

void encode_topk(Enc& e, Buffer logits, int rows, int V, int k, float temperature, Buffer out_v, Buffer out_i,
                 Buffer out_lse, const Scratch& s) {
  ARCH_PSO(p, "arch_topk");
  if (rows > s.max_rows || k < 1 || k > kSampleK) { fprintf(stderr, "arch: topk rows=%d k=%d invalid\n", rows, k); abort(); }
  uint32_t G = kTopkGroups, chunk = (V + G - 1) / G;
  if (chunk > 4 * kSampleT) { fprintf(stderr, "arch: topk V=%d too large\n", V); abort(); }
  SampleParams P{(uint32_t)V, G, chunk, temperature > 0 ? 1.0f / temperature : 1.0f, 0, 0, 0, (uint32_t)k};
  size_t nv = (size_t)s.max_rows * G * 64 * 4;
  e.set_pipeline(p);
  e.set_buffer(0, logits);
  e.set_buffer(1, s.sample_part.sub(0, nv));
  e.set_buffer(2, s.sample_part.sub(nv, nv));
  e.set_buffer(3, s.sample_part.sub(2 * nv, (size_t)s.max_rows * G * 8));
  e.set_buffer(4, out_v);
  e.set_buffer(5, out_i);
  e.set_buffer(6, out_lse);
  e.set_buffer(7, s.counters.sub((kCounterRows + s.max_rows) * 4, (size_t)s.max_rows * 4));
  e.set_value(8, P);
  e.dispatch_groups(G, rows, 1, kSampleT);
}

void encode_log_softmax(Enc& e, Buffer in, Buffer out, int rows, int V) {
  ARCH_PSO(p, "arch_log_softmax");
  uint32_t v = V;
  e.set_pipeline(p);
  e.set_buffer(0, in);
  e.set_buffer(1, out);
  e.set_value(2, v);
  e.dispatch_groups(rows, 1, 1, 1024);
}

uint32_t sample_top_p(const float* vals, const uint32_t* ids, int k, float lse, float temperature, float top_p,
                      double u) {
  if (temperature <= 0.0f || k <= 1) return ids[0];
  const double inv_t = 1.0 / temperature;
  double probs[kSampleK];
  double cum = 0.0;
  int keep = k;
  for (int i = 0; i < k; i++) {
    probs[i] = std::exp((double)vals[i] * inv_t - (double)lse);
    cum += probs[i];
    if (cum >= top_p) { keep = i + 1; break; }
  }
  double tot = 0.0;
  for (int i = 0; i < keep; i++) tot += probs[i];
  double target = u * tot, acc = 0.0;
  for (int i = 0; i < keep; i++) {
    acc += probs[i];
    if (target < acc) return ids[i];
  }
  return ids[keep - 1];
}

void encode_rmsnorm(Enc& e, Buffer x, Buffer w, Buffer y, int rows, int dim, float eps, int in_stride,
                    int out_stride) {
  ARCH_PSO(p_tg, "arch_rmsnorm");
  ARCH_PSO(p_sg, "arch_rmsnorm_sg");
  NormParams P{(uint32_t)rows, (uint32_t)dim, eps, w ? 1u : 0u, (uint32_t)(in_stride ? in_stride : dim),
               (uint32_t)(out_stride ? out_stride : dim)};
  // one simdgroup per row only pays off with many rows (or tiny rows); a single row uses the whole threadgroup
  bool small = dim <= 128 || (dim <= 1024 && rows >= 16);
  e.set_pipeline(small ? p_sg : p_tg);
  e.set_buffer(0, x);
  e.set_buffer(1, w ? w : x);
  e.set_buffer(2, y);
  e.set_value(3, P);
  if (small) e.dispatch_groups((rows + 7) / 8, 1, 1, 256);
  else e.dispatch_groups(rows, 1, 1, std::min(1024, std::max(32, (dim / 4 + 31) / 32 * 32)));
}

}  // namespace ms::arch
