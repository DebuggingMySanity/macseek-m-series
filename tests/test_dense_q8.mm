// MACSEEK_DENSE_Q8: BF16 -> Q8_0 conversion error against the reference dequantizer, tensor selection, and (when
// MACSEEK_MODEL is a BF16 file) one real layer + output head loaded both ways: same shapes, error, and every kernel path.
#include "quant_test_util.hpp"
#include "store/weights.hpp"
#include <algorithm>
#include <cstdlib>
#include <string>
using ref::dequant_row;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

struct Err { double rel = 0, worst = 0; };
static Err err(const uint16_t* a, const uint8_t* b, size_t n) {
  std::vector<float> x(n), y(n);
  dequant_row(ref::QType::BF16, (const uint8_t*)a, x.data(), n); dequant_row(ref::QType::Q8_0, b, y.data(), n);
  double se = 0, sx = 0; Err r;
  for (size_t k = 0; k < n; k += 32) {
    float m = 0; for (int i = 0; i < 32; i++) m = std::max(m, std::fabs(x[k + i]));
    for (int i = 0; i < 32; i++) {
      const double e = std::fabs((double)x[k + i] - y[k + i]); se += e * e; sx += (double)x[k + i] * x[k + i];
      if (m > 7.8e-3f) r.worst = std::max(r.worst, e / (m / 127.0));   // below that the fp16 scale is denormal (format limit)
      else CHECK(e <= 0.6 * m / 127 + 4e-6, "small block (max %g) error %g", m, e);
    }
  }
  r.rel = sx > 0 ? std::sqrt(se / sx) : 0; return r;
}

int main() {
  {  // synthetic: normal weights with block scales over 6 decades, plus all-zero and single-spike blocks
    const size_t n = 32 * 40000; std::vector<uint16_t> a(n); std::vector<uint8_t> b(n / 32 * 34);
    std::mt19937 r(3); std::normal_distribution<float> nd(0, 1); std::uniform_real_distribution<float> ex(-5, 1);
    for (size_t k = 0; k < n; k += 32) {
      const float s = std::pow(10.f, ex(r));
      for (int i = 0; i < 32; i++) {
        float f = (k / 32) % 97 == 0 ? 0.f : (k / 32) % 89 == 0 ? (i == 7 ? -s : 0.f) : s * nd(r);
        uint32_t u; memcpy(&u, &f, 4); a[k + i] = (uint16_t)(u >> 16);
      }
    }
    ms::bf16_to_q8_0(a.data(), b.data(), n);
    Err e = err(a.data(), b.data(), n);
    printf("synthetic: relative rms error %.5f, worst %.3f of one step\n", e.rel, e.worst);
    CHECK(e.worst < 0.60 && e.rel < 0.01, "conversion error");
  }
  {  // selection
    auto T = [](const char* n, ms::GType t, int64_t c) { ms::TensorInfo i; i.name = n; i.type = t; i.n_dims = 4; i.ne[0] = c; i.ne[1] = 64; return i; };
    CHECK(ms::dense_q8_candidate(T("blk.12.attn_output_a.weight", ms::GType::BF16, 4096)) && ms::dense_q8_candidate(T("output.weight", ms::GType::BF16, 5120)), "selected");
    for (const char* n : {"blk.3.indexer.attn_q_b.weight", "blk.3.ffn_gate_inp.weight", "blk.3.engram_kv.weight", "token_embd.weight", "blk.3.attn_compressor_kv.weight"})
      CHECK(!ms::dense_q8_candidate(T(n, ms::GType::BF16, 5120)), "%s must stay", n);
    CHECK(!ms::dense_q8_candidate(T("blk.3.attn_q_b.weight", ms::GType::Q6_K, 1280)), "only BF16");
  }
  {  // the shapes of the converted tensors, on synthetic weights: each verified row must equal a plain decode bit for bit
    struct S { const char* n; int rows, cols, groups; };
    for (const S& s : {S{"attn_q_a", 1280, 5120, 1}, S{"attn_q_b", 32768, 1280, 1}, S{"attn_kv", 512, 5120, 1}, S{"attn_output_a", 8192, 4096, 8},
                       S{"attn_output_b", 5120, 8192, 1}, S{"output head", 129280, 5120, 1}}) {
      const size_t n = (size_t)s.rows * s.cols; const int xs = s.cols * s.groups;
      auto bf = ref::random_blocks(ref::QType::BF16, (int64_t)n, 5, .02f);
      ms::Buffer w = ms::Device::get().alloc(n / 32 * 34, "w", false); ms::bf16_to_q8_0((const uint16_t*)bf.data(), (uint8_t*)w.cpu(), n);
      auto xv = qt::randvec((size_t)xs * 8, 11); ms::Buffer X = qt::upload(xv.data(), xv.size() * 4), one = ms::Device::get().alloc((size_t)s.rows * 8 * 4), many = ms::Device::get().alloc((size_t)s.rows * 8 * 4);
      { ms::Enc c; for (int i = 0; i < 8; i++) ms::q::encode_matvec(c, ms::q::QType::Q8_0, w, s.rows, s.cols, X.sub((size_t)i * xs * 4, (size_t)xs * 4), one.sub((size_t)i * s.rows * 4, (size_t)s.rows * 4), false, s.groups); c.wait(); }
      bool same = true;
      for (int k : {2, 3, 4, 5, 8}) {
        { ms::Enc c; ms::q::encode_matvec_exact_n(c, ms::q::QType::Q8_0, w, s.rows, s.cols, X, many, k, false, s.groups); c.wait(); }
        same &= !memcmp(one.cpu(), many.cpu(), (size_t)s.rows * k * 4);
      }
      printf("%-14s %6d x %4d Q8_0: verify rows %s\n", s.n, s.rows, s.cols, same ? "equal plain decode" : "DIFFER");
      CHECK(same, "%s exact_n", s.n);
      for (ms::Buffer* b : {&w, &X, &one, &many}) ms::Device::get().release(*b);
    }
  }
  const char* mp = getenv("MACSEEK_MODEL");
  if (!mp || !ms::Gguf::exists(mp)) { printf("no model: real-weight part SKIPPED\n%s\n", fails ? "FAILED" : "all OK"); return fails != 0; }
  ms::Gguf g(mp);
  uint64_t before = 0, after = 0; int cnt = 0;
  for (auto& t : g.tensors()) if (ms::dense_q8_candidate(t)) { cnt++; before += t.nbytes; after += t.nbytes / 64 * 34; }
  printf("file: %d tensors, %.2f GiB BF16 -> %.2f GiB Q8_0, %.2f GiB less\n", cnt, before / 1073741824.0, after / 1073741824.0, (before - after) / 1073741824.0);
  if (!cnt) { printf("no BF16 dense tensors: SKIPPED\n"); return fails != 0; }
  ms::WeightsOptions o; o.mlock = false;
  o.filter = [](const ms::TensorInfo& t) { return t.name.rfind("blk.7.", 0) == 0 || t.name == "output.weight"; };
  ms::Weights w0(g, o); o.dense_q8 = true; ms::Weights w1(g, o);
  printf("subset: plain %.2f GiB resident, q8 %.2f GiB resident, convert %.0f ms\n", w0.arena_bytes() / 1073741824.0, w1.arena_bytes() / 1073741824.0, w1.q8_ms());
  CHECK(w0.all().size() == w1.all().size() && w0.arena_bytes() - w1.arena_bytes() + (64 << 14) > (uint64_t)w1.q8_saved(), "arena did not shrink");
  for (auto& t0 : w0.all()) {
    const ms::WTensor& t1 = w1.at(t0.name);
    if (!ms::dense_q8_candidate(*t0.info)) { CHECK(t1.type == t0.type && !memcmp(t0.host, t1.host, t0.nbytes), "%s changed", t0.name.c_str()); continue; }
    CHECK(t1.type == ms::GType::Q8_0 && t1.ne[0] == t0.ne[0] && t1.ne[1] == t0.ne[1], "%s meta", t0.name.c_str());
    const size_t nel = t0.nbytes / 2; Err e = err((const uint16_t*)t0.host, (const uint8_t*)t1.host, nel);
    const int rows = (int)t0.ne[1], cols = (int)t0.ne[0], groups = t0.name.find("attn_output_a") != std::string::npos ? 8 : 1, xs = cols * groups, N = 40;
    auto xv = qt::randvec((size_t)xs * N, 11); auto X = qt::upload(xv.data(), xv.size() * 4);
    auto run = [&](const ms::WTensor& t, int n, int kind) {
      auto Y = ms::Device::get().alloc((size_t)rows * n * 4); { ms::Enc c; auto q = (ms::q::QType)(int)t.type;
        if (kind == 0) ms::q::encode_matvec(c, q, t.buf, rows, cols, X, Y, false, groups);
        else if (kind == 1) ms::q::encode_matvec_n(c, q, t.buf, rows, cols, X, Y, n, false, groups);
        else if (kind == 2) ms::q::encode_matvec_exact_n(c, q, t.buf, rows, cols, X, Y, n, false, groups);
        else ms::q::encode_matmul(c, q, t.buf, rows, cols, X, Y, n);
        c.wait(); }
      std::vector<float> v((float*)Y.cpu(), (float*)Y.cpu() + (size_t)rows * n); ms::Device::get().release(Y); return v; };
    std::vector<double> yr, mg; qt::ref_matvec(ms::q::QType::Q8_0, (const uint8_t*)t1.host, rows, cols, xv.data(), yr, mg, groups);
    auto a = run(t0, 1, 0), b = run(t1, 1, 0); double d = 0, s = 0; for (int i = 0; i < rows; i++) { d += std::pow((double)a[i] - b[i], 2); s += (double)a[i] * a[i]; }
    double k[4]; k[0] = qt::max_norm_err(b.data(), yr, mg, rows);
    auto n4 = run(t1, 4, 1), x3 = run(t1, 3, 2); k[1] = qt::max_norm_err(n4.data(), yr, mg, rows); k[2] = qt::max_norm_err(x3.data(), yr, mg, rows);
    k[3] = groups == 1 ? qt::max_norm_err(run(t1, N, 3).data(), yr, mg, rows) : 0;   // prefill splits attn_output_a into groups itself
    CHECK(!memcmp(b.data(), x3.data(), rows * 4), "%s exact_n differs from single", t0.name.c_str());
    CHECK(k[0] < 1e-4 && k[1] < 1e-4 && k[2] < 1e-4 && k[3] < 2e-3, "%s kernel error %g %g %g %g", t0.name.c_str(), k[0], k[1], k[2], k[3]);
    CHECK(e.worst < 0.60, "%s conversion", t0.name.c_str());
    printf("%-30s weights rel err %.5f worst %.3f step | output rel diff %.5f | kernel err %.1e %.1e %.1e %.1e\n", t0.name.c_str(), e.rel, e.worst, std::sqrt(d / s), k[0], k[1], k[2], k[3]);
    ms::Device::get().release(X);
  }
  printf("%s\n", fails ? "FAILED" : "all OK"); return fails != 0;
}
