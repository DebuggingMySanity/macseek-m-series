// Engram gate (GPU) + IQ4_NL engram-row dequant + Q6_K embedding-row dequant vs CPU reference.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>
#include "core/metal.hpp"
#include "core/model_path.hpp"
#include "kernels/arch.hpp"
#include "ref/arch_ref.hpp"
#include "ref/arch_testutil.hpp"
#include "ref/dequant.hpp"

using namespace ms;
using arch_test::close;

static Buffer up(const void* p, size_t n) {
  Buffer b = Device::get().alloc(n);
  memcpy(b.cpu(), p, n);
  return b;
}

// random block bytes with a finite, moderate f16 scale at the given offset within each block
static void rand_blocks(arch_test::Rng& r, uint8_t* p, size_t nblk, size_t bsize, size_t d_off) {
  for (size_t b = 0; b < nblk; b++) {
    for (size_t i = 0; i < bsize; i++) p[b * bsize + i] = (uint8_t)r.u32();
    uint16_t h = (uint16_t)((r.u32() & 0x8000) | ((uint16_t)(8 + r.u32() % 10) << 10) | (r.u32() & 1023));
    memcpy(p + b * bsize + d_off, &h, 2);
  }
}

static bool bitexact(const char* what, const float* a, const float* b, size_t n) {
  size_t bad = 0;
  for (size_t i = 0; i < n; i++) bad += memcmp(&a[i], &b[i], 4) != 0;
  printf("  %-44s %s (%zu / %zu differ)\n", what, bad ? "FAIL" : "ok   bit-exact", bad, n);
  return bad == 0;
}

int main() {
  arch_test::Rng r(7);
  auto& d = Device::get();
  auto s = arch::Scratch::create(64, 4);
  bool ok = true;

  // ---- engram gate ----
  std::vector<float> wg(4 * 5120);
  bool real_w = arch_test::read_tensor_f32("blk.1.engram_gate.weight", wg);
  if (!real_w) for (auto& v : wg) v = r.uniform(0.2f, 2.0f);
  else {
    double mn = 1e30, mx = -1e30, sum = 0;
    for (float v : wg) { mn = std::min(mn, (double)v); mx = std::max(mx, (double)v); sum += v; }
    printf("real blk.1.engram_gate [4][5120]: min %.4g max %.4g mean %.4g\n", mn, mx, sum / wg.size());
  }
  for (int n : {1, 3, 33}) {
    std::vector<float> h(n * 20480), kv(n * 25600);
    r.fill_normal(h.data(), h.size(), 1.0f);
    r.fill_normal(kv.data(), kv.size(), 0.5f);
    // make some tokens have strongly aligned / anti-aligned keys so the gate covers its range
    for (int t = 0; t < n; t++)
      for (int j = 0; j < 4; j++) {
        float a = (t + j) % 3 == 0 ? 3.0f : (t + j) % 3 == 1 ? -3.0f : 0.0f;
        for (int i = 0; i < 5120; i++) kv[t * 25600 + j * 5120 + i] += a * h[t * 20480 + j * 5120 + i];
      }
    Buffer bh = up(h.data(), h.size() * 4), bkv = up(kv.data(), kv.size() * 4), bw = up(wg.data(), wg.size() * 4);
    Buffer bg = d.alloc(n * 16);
    { Enc e; arch::encode_engram_gate(e, bh, bkv, bw, n, s, bg); e.wait(); }
    std::vector<float> rg(n * 4);
    for (int t = 0; t < n; t++) ref_arch::engram_gate(&h[t * 20480], &kv[t * 25600], wg.data(), &rg[t * 4]);
    printf("engram_gate n=%d (%s weights), gates[0..3] = %.4f %.4f %.4f %.4f\n", n, real_w ? "real" : "synthetic", rg[0],
           rg[1], rg[2], rg[3]);
    ok &= close("gate", (float*)bg.cpu(), rg.data(), rg.size(), 1e-5f, 1e-4f);
    ok &= close("h", (float*)bh.cpu(), h.data(), h.size(), 1e-5f, 1e-5f);
  }

  // ---- IQ4_NL rows ----
  {
    const int n_rows = 24 * 5, stride = 160;  // padded stride exercises row_stride
    std::vector<uint8_t> raw(n_rows * stride);
    for (int i = 0; i < n_rows; i++) rand_blocks(r, &raw[i * stride], 8, 18, 0);
    Buffer bs = up(raw.data(), raw.size()), bd = d.alloc(n_rows * 256 * 4);
    { Enc e; arch::encode_iq4nl_rows(e, bs, stride, bd, n_rows); e.wait(); }
    std::vector<float> ref(n_rows * 256);
    for (int i = 0; i < n_rows; i++) ref_arch::iq4nl_row(&raw[i * stride], &ref[i * 256], 256);
    printf("iq4nl_rows synthetic\n");
    ok &= bitexact("rows", (float*)bd.cpu(), ref.data(), ref.size());
    arch_test::TensorInfo t;
    if (arch_test::find_tensor("per_layer_token_embd.weight", t) && !arch_test::model_dir().empty()) {
      const uint64_t rows[6] = {0, 1, 16000057, 384006168, 500000000, 768022849};
      std::vector<uint8_t> rr(6 * 144);
      bool rd = true;
      for (int i = 0; i < 6; i++) rd &= arch_test::read_tensor_bytes(t, rows[i] * 144, 144, &rr[i * 144]);
      Buffer bs2 = up(rr.data(), rr.size()), bd2 = d.alloc(6 * 256 * 4);
      { Enc e; arch::encode_iq4nl_rows(e, bs2, 144, bd2, 6); e.wait(); }
      std::vector<float> ref2(6 * 256);
      for (int i = 0; i < 6; i++) ref_arch::iq4nl_row(&rr[i * 144], &ref2[i * 256], 256);
      printf("iq4nl_rows real per_layer_token_embd rows (read %s), row0[0..3] = %g %g %g %g\n", rd ? "ok" : "FAILED",
             ref2[0], ref2[1], ref2[2], ref2[3]);
      ok &= rd && bitexact("real rows", (float*)bd2.cpu(), ref2.data(), ref2.size());
    }
  }

  // ---- Q6_K embedding rows -> 4 hc copies ----
  {
    const int n = 5, stride = 4200;
    std::vector<uint8_t> raw(n * stride);
    for (int i = 0; i < n; i++) rand_blocks(r, &raw[i * stride], 20, 210, 208);
    arch_test::TensorInfo t;
    bool real = arch_test::find_tensor("token_embd.weight", t) && !arch_test::model_dir().empty();
    if (real) {  // rows 0..2 from the real table
      const int toks[3] = {0, 3000, 129279};
      for (int i = 0; i < 3; i++) real &= arch_test::read_tensor_bytes(t, (uint64_t)toks[i] * 4200, 4200, &raw[i * stride]);
    }
    Buffer bs = up(raw.data(), raw.size()), bh = d.alloc(n * 20480 * 4), b1 = d.alloc(n * 5120 * 4);
    {
      Enc e;
      arch::encode_embed_q6k(e, bs, stride, bh, n, 4);
      arch::encode_embed_q6k(e, bs, stride, b1, n, 1);
      e.wait();
    }
    std::vector<float> ref(n * 20480), ref1(n * 5120);
    for (int i = 0; i < n; i++) {
      ref_arch::q6k_row(&raw[i * stride], &ref1[i * 5120], 5120);
      for (int j = 0; j < 4; j++) memcpy(&ref[i * 20480 + j * 5120], &ref1[i * 5120], 5120 * 4);
    }
    printf("embed_q6k (%s rows 0..2 + synthetic)\n", real ? "real token_embd" : "synthetic");
    ok &= bitexact("h (4 copies)", (float*)bh.cpu(), ref.data(), ref.size());
    ok &= bitexact("x (1 copy)", (float*)b1.cpu(), ref1.data(), ref1.size());
  }

  // ---- Q4_K, Q3_K, Q2_K, Q5_K, Q6_K, Q8_0, and BF16 engram rows ----
  for (auto [gt, stride, label] : std::vector<std::tuple<ms::q::QType, uint32_t, const char*>>{
           {ms::q::QType::Q4_K, 144u, "q4k_rows (exact 144 B)"},
           {ms::q::QType::Q3_K, 110u, "q3k_rows (exact 110 B)"},
           {ms::q::QType::Q3_K, 128u, "q3k_rows (strided 128 B)"},
           {ms::q::QType::Q2_K, 84u, "q2k_rows (exact 84 B)"},
           {ms::q::QType::Q5_K, 176u, "q5k_rows (exact 176 B)"},
           {ms::q::QType::Q6_K, 210u, "q6k_rows (exact 210 B)"},
           {ms::q::QType::Q8_0, 272u, "q8_0_rows (exact 272 B)"},
           {ms::q::QType::BF16, 512u, "bf16_rows (exact 512 B)"},
       }) {
    const int n_rows = 24 * 4;
    const size_t rb = ms::q::row_bytes(gt, 256);
    std::vector<uint8_t> raw(n_rows * stride, 0);
    for (int i = 0; i < n_rows; i++) {
      auto blk = ref::random_blocks(gt, 256, 700 + i + (int)gt * 17);
      memcpy(&raw[i * stride], blk.data(), rb);
    }
    Buffer bs = up(raw.data(), raw.size()), bd = d.alloc(n_rows * 256 * 4);
    { Enc e; arch::encode_engram_rows(e, (int)gt, bs, stride, bd, n_rows); e.wait(); }
    std::vector<float> rf(n_rows * 256);
    for (int i = 0; i < n_rows; i++) ref::dequant_row(gt, &raw[i * stride], &rf[i * 256], 256);
    ok &= bitexact(label, (float*)bd.cpu(), rf.data(), rf.size());
  }

  // ---- F8_E4M3 engram rows (exhaustively covers all 256 byte encodings!) ----
  {
    const int n_rows = 4;
    const uint32_t stride = 256;
    std::vector<uint8_t> raw(n_rows * stride);
    for (int i = 0; i < n_rows * 256; i++) raw[i] = (uint8_t)(i & 255);
    Buffer bs = up(raw.data(), raw.size()), bd = d.alloc(n_rows * 256 * 4);
    { Enc e; arch::encode_engram_rows(e, 43, bs, stride, bd, n_rows); e.wait(); }
    const float* got = (const float*)bd.cpu();
    int bad = 0;
    for (int i = 0; i < n_rows * 256; i++) {
      uint8_t x = raw[i];
      uint32_t s = (x >> 7) & 1u, e = (x >> 3) & 0xFu, m = x & 7u;
      if (e == 15 && m == 7) {
        if (!std::isnan(got[i])) bad++;
      } else {
        float expect = e == 0 ? ((s ? -1.f : 1.f) * ((float)m / 512.f))
                              : ((s ? -1.f : 1.f) * std::ldexp(1.f + (float)m / 8.f, (int)e - 7));
        if (memcmp(&got[i], &expect, 4) != 0) bad++;
      }
    }
    printf("  %-36s %s (%d bad)\n", "f8_e4m3_rows (all 256 values)", bad ? "FAIL" : "bit-exact", bad);
    ok &= (bad == 0);
  }

  // ---- Q5_K embedding rows -> 4 hc copies and 1 copy ----
  {
    const int n = 5;
    const uint32_t stride = 3520;  // 20 * 176 B
    std::vector<uint8_t> raw(n * stride);
    for (int i = 0; i < n; i++) {
      auto row = ref::random_blocks(ms::q::QType::Q5_K, 5120, 900 + i);
      memcpy(&raw[i * stride], row.data(), stride);
    }
    Buffer bs = up(raw.data(), raw.size()), bh = d.alloc(n * 20480 * 4), b1 = d.alloc(n * 5120 * 4);
    {
      Enc e;
      arch::encode_embed(e, (int)ms::q::QType::Q5_K, bs, stride, bh, n, 4);
      arch::encode_embed(e, (int)ms::q::QType::Q5_K, bs, stride, b1, n, 1);
      e.wait();
    }
    std::vector<float> rf(n * 20480), rf1(n * 5120);
    for (int i = 0; i < n; i++) {
      ref::dequant_row(ms::q::QType::Q5_K, &raw[i * stride], &rf1[i * 5120], 5120);
      for (int j = 0; j < 4; j++) memcpy(&rf[i * 20480 + j * 5120], &rf1[i * 5120], 5120 * 4);
    }
    ok &= bitexact("embed_q5k h (4 copies)", (float*)bh.cpu(), rf.data(), rf.size());
    ok &= bitexact("embed_q5k x (1 copy)", (float*)b1.cpu(), rf1.data(), rf1.size());
  }

  // ---- Q8_0 embedding rows -> 4 hc copies and 1 copy ----
  {
    const int n = 5;
    const uint32_t stride = 5440;  // 160 * 34 B
    std::vector<uint8_t> raw(n * stride);
    for (int i = 0; i < n; i++) {
      auto row = ref::random_blocks(ms::q::QType::Q8_0, 5120, 950 + i);
      memcpy(&raw[i * stride], row.data(), stride);
    }
    Buffer bs = up(raw.data(), raw.size()), bh = d.alloc(n * 20480 * 4), b1 = d.alloc(n * 5120 * 4);
    {
      Enc e;
      arch::encode_embed(e, (int)ms::q::QType::Q8_0, bs, stride, bh, n, 4);
      arch::encode_embed(e, (int)ms::q::QType::Q8_0, bs, stride, b1, n, 1);
      e.wait();
    }
    std::vector<float> rf(n * 20480), rf1(n * 5120);
    for (int i = 0; i < n; i++) {
      ref::dequant_row(ms::q::QType::Q8_0, &raw[i * stride], &rf1[i * 5120], 5120);
      for (int j = 0; j < 4; j++) memcpy(&rf[i * 20480 + j * 5120], &rf1[i * 5120], 5120 * 4);
    }
    ok &= bitexact("embed_q8_0 h (4 copies)", (float*)bh.cpu(), rf.data(), rf.size());
    ok &= bitexact("embed_q8_0 x (1 copy)", (float*)b1.cpu(), rf1.data(), rf1.size());
  }

  // ---- BF16 & F16 embedding rows -> 4 hc copies and 1 copy ----
  for (auto [gt, name] : std::vector<std::pair<ms::q::QType, const char*>>{
           {ms::q::QType::BF16, "embed_bf16"}, {ms::q::QType::F16, "embed_f16"}}) {
    const int n = 4;
    const uint32_t stride = 5120 * 2;
    std::vector<uint8_t> raw(n * stride);
    for (int i = 0; i < n; i++) {
      auto row = ref::random_blocks(gt, 5120, 980 + i + (int)gt);
      memcpy(&raw[i * stride], row.data(), stride);
    }
    Buffer bs = up(raw.data(), raw.size()), bh = d.alloc(n * 20480 * 4), b1 = d.alloc(n * 5120 * 4);
    {
      Enc e;
      arch::encode_embed(e, (int)gt, bs, stride, bh, n, 4);
      arch::encode_embed(e, (int)gt, bs, stride, b1, n, 1);
      e.wait();
    }
    std::vector<float> rf(n * 20480), rf1(n * 5120);
    for (int i = 0; i < n; i++) {
      ref::dequant_row(gt, &raw[i * stride], &rf1[i * 5120], 5120);
      for (int j = 0; j < 4; j++) memcpy(&rf[i * 20480 + j * 5120], &rf1[i * 5120], 5120 * 4);
    }
    ok &= bitexact((std::string(name) + " h (4 copies)").c_str(), (float*)bh.cpu(), rf.data(), rf.size());
    ok &= bitexact((std::string(name) + " x (1 copy)").c_str(), (float*)b1.cpu(), rf1.data(), rf1.size());
  }

  // ---- External standalone Engram GGUF path discovery (e.g. ISTA-DASLab #19 layout) ----
  {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "macseek_test_engram_disc";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / "engram", ec);
    auto touch = [](const fs::path& p) { std::ofstream f(p); f << "x"; };
    const fs::path main_split = tmp / "Model-00001-of-00002.gguf";
    const fs::path sub_engram = tmp / "engram" / "Model-Engram-IQ4_NL.gguf";
    const fs::path dir_engram = tmp / "Model-Engram-Q4_K.gguf";
    touch(main_split);
    touch(sub_engram);
    bool disc_ok = true;
    // With only engram/ subdir present: find_split1_in_dir picks main_split, find_engram_path picks engram/*.gguf
    disc_ok &= (find_split1_in_dir(tmp.string()) == main_split.string());
    if (!getenv("MACSEEK_ENGRAM") && !getenv("MACSEEK_ENGRAM_GGUF") && !getenv("MACSEEK_MODEL_DIR")) {
      disc_ok &= (find_engram_path(main_split.string()) == sub_engram.string());
      // Same-dir Engram takes precedence over engram/ subdir, and find_split1_in_dir ignores Engram-* when single-file
      touch(dir_engram);
      disc_ok &= (find_engram_path(main_split.string()) == dir_engram.string());
      fs::remove(main_split, ec);
      const fs::path single_main = tmp / "Model-Q1_0.gguf";
      touch(single_main);
      disc_ok &= (find_split1_in_dir(tmp.string()) == single_main.string());
      // Basename-only model path ("Model-Q1_0.gguf") must probe "." (and "./engram") just like "./Model-Q1_0.gguf"
      const fs::path orig_cwd = fs::current_path(ec);
      fs::current_path(tmp, ec);
      disc_ok &= (find_engram_path("Model-Q1_0.gguf") == "./Model-Engram-Q4_K.gguf");
      fs::remove(dir_engram, ec);
      disc_ok &= (find_engram_path("Model-Q1_0.gguf") == "./engram/Model-Engram-IQ4_NL.gguf");
      fs::current_path(orig_cwd, ec);
      // Integrated single-file model whose name contains "Engram-" must still be discovered when alone in a dir
      const fs::path solo = tmp / "solo_integrated";
      fs::create_directories(solo, ec);
      const fs::path integrated = solo / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K.gguf";
      touch(integrated);
      disc_ok &= (find_split1_in_dir(solo.string()) == integrated.string());
      disc_ok &= (find_engram_path(integrated.string()) != integrated.string());
    }
    fs::remove_all(tmp, ec);
    printf("  %-44s %s\n", "find_engram_path / find_split1_in_dir", disc_ok ? "ok" : "FAIL");
    ok &= disc_ok;
  }
  printf(ok ? "test_arch_engram: ALL OK\n" : "test_arch_engram: FAILED\n");
  return ok ? 0 : 1;
}
