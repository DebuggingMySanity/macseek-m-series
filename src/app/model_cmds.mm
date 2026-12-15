#include <algorithm>
// Model-backed CLI commands: gen, logits, snapshot, bench. Hooked from main.cpp.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "core/env.hpp"
#include "core/timer.hpp"
#include "model/ds41.hpp"
#include "model/spec_drafter.hpp"
#include "store/experts.hpp"
#include "store/memguard.hpp"
#include "tok/tokenizer.hpp"

namespace {
std::string arg(int argc, char** argv, const char* k, const char* dflt = "") {
  for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
  return dflt;
}
bool flag(int argc, char** argv, const char* k) { for (int i = 2; i < argc; i++) if (!strcmp(argv[i], k)) return true; return false; }
std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  size_t n = (size_t)f.tellg() / 4; f.seekg(0);
  std::vector<int32_t> v(n); f.read((char*)v.data(), n * 4);
  return v;
}
void write_logits(const std::string& path, const std::vector<int32_t>& toks, const float* rows, int n_pos, int V, int first_pos) {
  std::ofstream f(path, std::ios::binary);
  uint32_t hdr[7] = {1, (uint32_t)toks.size(), (uint32_t)V, 0, 0, (uint32_t)first_pos, (uint32_t)n_pos};
  f.write("MSLG", 4); f.write((const char*)hdr, sizeof hdr);
  f.write((const char*)toks.data(), toks.size() * 4);
  f.write((const char*)rows, (size_t)n_pos * V * 4);
}
}  // namespace

// macseek logits --ids a.ids[,b.ids...] --out a.logits[,b.logits...]   (full logits at every position; n <= 1024 each)
static std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> v; size_t a = 0;
  while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) v.push_back(s.substr(a, b - a)); a = b + 1; }
  return v;
}
int cmd_logits(int argc, char** argv) {
  auto ins = split_csv(arg(argc, argv, "--ids")), outs = split_csv(arg(argc, argv, "--out"));
  if (ins.empty() || ins.size() != outs.size()) { fprintf(stderr, "logits: --ids and --out lists must match\n"); return 2; }
  ms::ds41::Model m;
  const int V = m.config().vocab;
  for (size_t i = 0; i < ins.size(); i++) {
    auto toks = read_ids(ins[i]);
    const int n = (int)toks.size();
    std::vector<float> lg((size_t)n * V);
    m.reset();
    ms::Timer t;
    // --decode K: positions 0..K-1 by prefill, the rest token by token through decode() (teacher forcing). Checks the
    // decode kernels (hc step, router, decode attention, MoE table path) against the same oracle as prefill.
    const int dk = std::stoi(arg(argc, argv, "--decode", "0"));
    if (dk > 0 && dk < n) {
      m.prefill(toks.data(), dk, lg.data());
      for (int p = dk; p < n; p++) m.decode(toks[p], lg.data() + (size_t)p * V);
    } else {
      m.prefill(toks.data(), n, lg.data());
    }
    fprintf(stderr, "logits: %s %d tokens in %.2f s (%.1f tok/s)\n", ins[i].c_str(), n, t.ms() / 1e3, n / (t.ms() / 1e3));
    write_logits(outs[i], toks, lg.data(), n, V, 0);
  }
  if (flag(argc, argv, "--stats")) fprintf(stderr, "%s\n", m.stats_report().c_str());
  return 0;
}

// macseek snapshot --ids corpus.ids --save state.bin [--n N]
int cmd_snapshot(int argc, char** argv) {
  auto toks = read_ids(arg(argc, argv, "--ids"));
  int n = std::stoi(arg(argc, argv, "--n", "0"));
  if (n <= 0 || n > (int)toks.size()) n = (int)toks.size();
  ms::ds41::Model m;
  ms::Timer t;
  const int chunk = (int)std::max<long>(1, std::atol(getenv("MACSEEK_SNAP_PIECE") ? getenv("MACSEEK_SNAP_PIECE") : "32768"));
  for (int i = 0; i < n; i += chunk) {
    int c = std::min(chunk, n - i);
    ms::Timer tc;
    m.prefill(toks.data() + i, c);
    fprintf(stderr, "snapshot: %d / %d tokens, chunk %.1f tok/s, avg %.1f tok/s\n", i + c, n, c / (tc.ms() / 1e3), (i + c) / (t.ms() / 1e3));
  }
  std::string path = arg(argc, argv, "--save");
  if (!m.save_state(path)) { fprintf(stderr, "save failed\n"); return 1; }
  std::string rpath = arg(argc, argv, "--save-routing");
  if (!rpath.empty()) m.experts().write_routing_stats(rpath);
  fprintf(stderr, "snapshot: saved %s at pos %d (%.1f s)\n%s\n%s\n", path.c_str(), m.pos(), t.ms() / 1e3,
          m.prefill_profile().str().c_str(), m.stats_report().c_str());
  return 0;
}

// macseek bench --state s.bin --ids corpus.ids [--decode 128] [--prefill 2048] [--warm 8]
// Loads the snapshot, decodes N greedy tokens (after a few warm-up tokens), then reloads and times one prefill chunk
// of real corpus tokens at that depth. Prints one JSON line.
int cmd_bench(int argc, char** argv) {
  std::string st = arg(argc, argv, "--state");
  int nd = std::stoi(arg(argc, argv, "--decode", "128"));
  int np = std::stoi(arg(argc, argv, "--prefill", "2048"));
  int warm = std::stoi(arg(argc, argv, "--warm", "8"));
  auto corpus = read_ids(arg(argc, argv, "--ids"));
  ms::MemStatus m0 = ms::mem_status();
  ms::ds41::Model m;
  double load_s = 0;
  auto load = [&]() {
    ms::Timer t;
    if (!st.empty()) {
      if (!m.load_state(st)) { fprintf(stderr, "load_state failed\n"); exit(1); }
    } else {
      m.reset();
      if (corpus.size() > 1) m.prefill(corpus.data(), (int)corpus.size() - 1);
    }
    load_s = t.ms() / 1e3;
  };
  load();
  const int depth = m.pos();
  // decode: feed the corpus token at the current position, then follow greedy output
  int32_t tok = depth < (int)corpus.size() ? corpus[depth] : 1;
  for (int i = 0; i < warm; i++) tok = m.decode(tok);
  m.profile().reset();
  m.experts().reset_stats();
  ms::Timer td;
  uint64_t th = 1469598103934665603ull;   // FNV-1a over the generated ids: equal hash = identical greedy output
  std::string first;
  std::vector<int32_t> ref_toks;
  ref_toks.reserve(nd);
  const int32_t tok_after_warm = tok;
  for (int i = 0; i < nd; i++) {
    tok = m.decode(tok);
    ref_toks.push_back(tok);
    th = (th ^ (uint32_t)tok) * 1099511628211ull;
    if (i < 12) first += (i ? "," : "") + std::to_string(tok);
  }
  double dec_s = td.ms() / 1e3;
  auto& p = m.profile();
  ms::LayerStats es = m.experts().total_stats();
  // --verify-exact K: verify bit-exactness and wall-time of Model::verify_step(K) against ref_toks (both oracle & forced rollback)
  const int vex = std::stoi(arg(argc, argv, "--verify-exact", "0"));
  if (vex >= 2 && vex <= 8 && !st.empty()) {
    m.warmup_verify(vex);
    for (int mode = 0; mode < 2; mode++) {  // mode 0 = oracle (100% hit), mode 1 = forced rollback at K/2
      load();
      int32_t tk = depth < (int)corpus.size() ? corpus[depth] : 1;
      for (int i = 0; i < warm; i++) tk = m.decode(tk);
      m.profile().reset();
      m.experts().reset_stats();
      std::vector<int32_t> gen;
      gen.reserve(nd + 8);
      ms::Timer tv;
      int steps = 0;
      while ((int)gen.size() < nd) {
        int rem = nd - (int)gen.size();
        int k = std::min(vex, rem);
        int32_t in_buf[8], out_buf[8];
        in_buf[0] = tk;
        for (int j = 1; j < k; j++) {
          int idx = (int)gen.size() + j - 1;
          int32_t draft = idx < (int)ref_toks.size() ? ref_toks[idx] : 1;
          if (mode == 1 && j == std::max(1, k / 2)) draft = (draft + 7) % 100000;  // force exact rollback!
          in_buf[j] = draft;
        }
        int keep = m.verify_step(in_buf, k, out_buf);
        for (int j = 0; j < keep && (int)gen.size() < nd; j++) gen.push_back(out_buf[j]);
        tk = out_buf[keep - 1];
        steps++;
      }
      double ms_tot = tv.ms();
      int mis = 0;
      uint64_t vh = 1469598103934665603ull;
      for (int i = 0; i < nd; i++) {
        if (gen[i] != ref_toks[i]) mis++;
        vh = (vh ^ (uint32_t)gen[i]) * 1099511628211ull;
      }
      auto& vp = m.profile();
      fprintf(stderr, "verify-exact K=%d %s: %d/%d exact (hash %016llx vs %016llx) | %d steps, %.2f ms/step, %.2f tok/s | "
              "gpu_wait %.2f ms/step, io_stall %.2f ms/step, encode %.2f ms/step\n",
              vex, mode == 0 ? "ORACLE" : "ROLLBACK", nd - mis, nd, (unsigned long long)vh, (unsigned long long)th,
              steps, ms_tot / steps, nd / (ms_tot / 1e3),
              vp.gpu_wait_ms / steps, vp.io_stall_ms / steps, vp.encode_ms / steps);
      (void)tok_after_warm;
    }
  }
  // --spec K: live end-to-end bit-exact speculative decoding with 6-tier PPM/occurrence/resync/byte SpecDrafter
  const int spk = std::stoi(arg(argc, argv, "--spec", "0"));
  if (spk >= 2 && spk <= 8) {
    m.warmup_verify(spk);
    load();
    std::string tk_err;
    auto tk_obj = ms::tok::Tokenizer::load_from_gguf(ms::tok::default_gguf_path(), &tk_err);
    ms::ds41::SpecDrafter::Options so; so.max_k = spk;
    so.use_bigram = std::stoi(arg(argc, argv, "--spec-bigram", "1")) != 0;
    so.use_byte = std::stoi(arg(argc, argv, "--spec-byte", "1")) != 0;
    ms::ds41::SpecDrafter drafter(so, tk_obj.get());
    int idx_n = std::min((int)corpus.size(), depth);
    if (idx_n > 0) drafter.observe(corpus.data(), idx_n, false);
    drafter.mark_prompt_end();
    int32_t tk = depth < (int)corpus.size() ? corpus[depth] : 1;
    float last_m = -1.f;
    for (int i = 0; i < warm; i++) {
      drafter.observe_one(tk, true, last_m);
      ms::Timer tw;
      tk = m.decode(tk);
      drafter.record_step(1, 1, tw.ms(), 0);
      last_m = m.last_margin();
    }
    m.profile().reset();
    m.experts().reset_stats();
    std::vector<int32_t> gen;
    gen.reserve(nd + 8);
    ms::Timer ts;
    int steps = 0, spec_steps = 0;
    long drafts_prop = 0, drafts_acc = 0;
    while ((int)gen.size() < nd) {
      drafter.observe_one(tk, true, last_m);
      int32_t in_buf[8], out_buf[8];
      float pred_p[8], out_m[8];
      int tier = 0;
      int k = drafter.propose(tk, in_buf, tier, pred_p);
      int rem = nd - (int)gen.size();
      if (k > rem) k = rem;
      int keep = 1;
      ms::Timer tstep;
      if (k == 1) {
        out_buf[0] = m.decode(tk);
        out_m[0] = m.last_margin();
        keep = 1;
      } else {
        float reach[8];
        reach[0] = 1.0f;
        for (int j = 1; j < k; j++) reach[j] = reach[j - 1] * pred_p[j];
        keep = m.verify_step(in_buf, k, out_buf, out_m, reach);
        if (keep == 1) drafter.record_c2_check(out_buf[0]);
        spec_steps++;
        drafts_prop += (k - 1);
        drafts_acc += (keep - 1);
      }
      drafter.record_step(k, keep, tstep.ms(), tier, pred_p);
      for (int j = 0; j < keep && (int)gen.size() < nd; j++) {
        gen.push_back(out_buf[j]);
        if (j + 1 < keep) drafter.observe_one(out_buf[j], true, out_m[j]);
      }
      tk = out_buf[keep - 1];
      last_m = out_m[keep - 1];
      steps++;
    }
    double ms_tot = ts.ms();
    int mis = 0;
    uint64_t vh = 1469598103934665603ull;
    for (int i = 0; i < nd; i++) {
      if (gen[i] != ref_toks[i]) mis++;
      vh = (vh ^ (uint32_t)gen[i]) * 1099511628211ull;
    }
    fprintf(stderr, "spec K=%d: %d/%d exact (hash %016llx vs %016llx) | %.3f tok/s (%.2f ms/tok, base %.3f tok/s, %.2fx) | "
            "steps %d (spec %d) | drafts %ld/%ld (%.1f%%) | S4+ %ld/%ld S3 %ld/%ld Rs %ld/%ld By %ld/%ld Tri %ld/%ld Bi %ld/%ld Ra %ld/%ld In %ld/%ld | C[1,2,4,6]=%.1f,%.1f,%.1f,%.1f\n",
            spk, nd - mis, nd, (unsigned long long)vh, (unsigned long long)th,
            nd / (ms_tot / 1e3), ms_tot / nd, nd / dec_s, (nd / (ms_tot / 1e3)) / (nd / dec_s),
            steps, spec_steps, drafts_acc, drafts_prop, drafts_prop ? 100.0 * drafts_acc / drafts_prop : 0.0,
            drafter.tier_hits(1), drafter.tier_props(1), drafter.tier_hits(2), drafter.tier_props(2),
            drafter.tier_hits(5), drafter.tier_props(5), drafter.tier_hits(6), drafter.tier_props(6),
            drafter.tier_hits(3), drafter.tier_props(3), drafter.tier_hits(4), drafter.tier_props(4),
            drafter.tier_hits(7), drafter.tier_props(7), drafter.tier_hits(8), drafter.tier_props(8),
            drafter.cost_ms(1), drafter.cost_ms(2), drafter.cost_ms(4), drafter.cost_ms(6));
    // Also run a warm n=1 bracket right after --spec so warm-cache comparison is 100% fair!
    if (arg(argc, argv, "--warm-ctrl", "0") == "1") {
      load();
      int32_t wtk = depth < (int)corpus.size() ? corpus[depth] : 1;
      for (int i = 0; i < warm; i++) wtk = m.decode(wtk);
      ms::Timer twc;
      for (int i = 0; i < nd; i++) wtk = m.decode(wtk);
      double wms = twc.ms();
      fprintf(stderr, "warm-ctrl n=1: %.3f tok/s (%.2f ms/tok) | spec vs warm-ctrl: %.2fx\n",
              nd / (wms / 1e3), wms / nd, (nd / (ms_tot / 1e3)) / (nd / (wms / 1e3)));
    }
  }
  // --verify K: cost of K-token forward passes through the multi-token path right after decode (speculative-verify
  // cost model): 16 consecutive passes over the corpus continuation, warm expert cache. Printed to stderr.
  const int vk = std::stoi(arg(argc, argv, "--verify", "0"));
  if (vk > 0) {
    int at = m.pos();
    std::vector<double> ts;
    for (int r = 0; r < 16 && at + vk <= (int)corpus.size(); r++, at += vk) {
      ms::Timer tv;
      m.prefill(corpus.data() + at, vk);
      ts.push_back(tv.ms());
    }
    std::sort(ts.begin(), ts.end());
    if (!ts.empty()) fprintf(stderr, "verify: K=%d passes %zu median %.1f ms min %.1f ms max %.1f ms\n", vk, ts.size(), ts[ts.size() / 2], ts[0], ts.back());
  }
  // prefill chunk at depth
  double pf_s = 0;
  if (np > 0) {
    load();
    int s0 = std::min((int)corpus.size() - np, depth);
    if (s0 < 0) s0 = 0;
    ms::Timer tp;
    m.prefill(corpus.data() + s0, np);
    pf_s = tp.ms() / 1e3;
  }
  ms::MemStatus m1 = ms::mem_status();
  printf("{\"depth\": %d, \"decode_tokens\": %d, \"decode_tok_s\": %.3f, \"ms_per_token\": %.2f, \"gpu_wait_ms\": %.2f, "
         "\"expert_ms\": %.2f, \"engram_ms\": %.3f, \"encode_ms\": %.3f, \"gpu_ms\": %.2f, \"io_stall_ms\": %.2f, \"expert_hit_rate\": %.4f, \"miss_GB_per_token\": %.4f, "
         "\"prefill_tokens\": %d, \"prefill_tok_s\": %.2f, \"load_s\": %.2f, \"swap_grew\": %s, \"tok_hash\": \"%016llx\", \"first\": \"%s\", \"pf_issued\": %llu, \"pf_used\": %llu, \"pf_wasted\": %llu}\n",
         depth, nd, nd / dec_s, 1e3 * dec_s / nd, p.gpu_wait_ms / std::max(1, p.tokens), p.expert_ms / std::max(1, p.tokens),
         p.engram_ms / std::max(1, p.tokens), p.encode_ms / std::max(1, p.tokens), p.gpu_ms / std::max(1, p.tokens),
         p.io_stall_ms / std::max(1, p.tokens), es.hit_rate(),
         es.bytes_read / 1e9 / std::max(1, nd), np, np > 0 ? np / pf_s : 0.0, load_s, ms::swap_grew(m0, m1) ? "true" : "false", (unsigned long long)th, first.c_str(),
         (unsigned long long)es.prefetch_issued, (unsigned long long)es.prefetch_used, (unsigned long long)es.prefetch_wasted);
  std::string rpath = arg(argc, argv, "--save-routing");
  if (!rpath.empty()) m.experts().write_routing_stats(rpath);
  if (flag(argc, argv, "--stats")) fprintf(stderr, "%s\n", m.stats_report().c_str());
  return 0;
}

// macseek gen -p "text" [-n 64] [--chat] [--temp T] [--ids file]
int cmd_gen(int argc, char** argv) {
  std::string err;
  auto tk = ms::tok::Tokenizer::load_from_gguf(ms::tok::default_gguf_path(), &err);
  if (!tk) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
  std::vector<int32_t> ids;
  std::string idf = arg(argc, argv, "--ids");
  if (!idf.empty()) ids = read_ids(idf);
  else {
    std::string p = arg(argc, argv, "-p");
    if (flag(argc, argv, "--chat")) p = "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c><\xef\xbd\x9cUser\xef\xbd\x9c>" + p + "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c></think>";
    ids = tk->encode(p, true, false);
  }
  int n = std::stoi(arg(argc, argv, "-n", "64"));
  float temp = std::stof(arg(argc, argv, "--temp", "0"));
  bool ignore_eos = flag(argc, argv, "--ignore-eos");
  int spec_k = std::stoi(arg(argc, argv, "--spec", std::to_string((int)ms::env_int("MACSEEK_SPEC", 8)).c_str()));
  if (temp > 0.f || spec_k < 2) spec_k = 0;
  if (spec_k > 8) spec_k = 8;
  ms::ds41::Model m;
  if (spec_k >= 2) m.warmup_verify(spec_k);
  // --state S: continue from a snapshot; the prompt is ids[pos..] (the snapshot holds ids[0..pos))
  std::string st = arg(argc, argv, "--state");
  size_t from = 0;
  if (!st.empty()) { if (!m.load_state(st)) { fprintf(stderr, "load_state failed\n"); return 1; } from = (size_t)m.pos(); }
  ms::Timer t;
  int32_t tok = m.prefill(ids.data() + from, (int)(ids.size() - from));
  double pf = t.ms() / 1e3;
  fprintf(stderr, "prefill: %zu tokens in %.2f s (%.1f tok/s)\n", ids.size() - from, pf, (ids.size() - from) / pf);
  std::unique_ptr<ms::ds41::SpecDrafter> drafter;
  if (spec_k >= 2) {
    ms::ds41::SpecDrafter::Options so; so.max_k = spec_k;
    drafter = std::make_unique<ms::ds41::SpecDrafter>(so, tk.get());
    if (!ids.empty()) drafter->observe(ids.data(), (int)ids.size(), false);
    drafter->mark_prompt_end();
  }
  std::string text;
  std::vector<double> win;  // tok/s per 64-token window (sustained-speed check)
  ms::Timer tw;
  ms::tok::StreamDecoder dec(*tk);
  ms::Timer td;
  int i = 0, spec_steps = 0;
  long drafts_acc = 0, drafts_prop = 0;
  float last_m = -1.f;
  const bool quiet = flag(argc, argv, "--quiet");
  auto emit_tok = [&](int32_t tk_id) -> bool {
    if (!ignore_eos && tk->is_eog(tk_id)) return false;
    std::string s = dec.push(tk_id);
    text += s;
    if (!quiet) { fwrite(s.data(), 1, s.size(), stdout); fflush(stdout); }
    i++;
    if (i % 64 == 0) { win.push_back(64 / (tw.ms() / 1e3)); tw.reset(); }
    return true;
  };
  while (i < n) {
    if (!emit_tok(tok)) break;
    if (i >= n) break;
    if (!drafter) {
      tok = m.decode(tok, nullptr, temp, 1234 + i);
      continue;
    }
    drafter->observe_one(tok, true, last_m);
    int32_t in_buf[8], out_buf[8];
    float pred_p[8], out_m[8];
    int tier = 0;
    int k = drafter->propose(tok, in_buf, tier, pred_p);
    k = std::min(k, n - i);
    if (!ignore_eos) {
      for (int j = 1; j < k; j++) if (tk->is_eog(in_buf[j])) { k = j; break; }
    }
    ms::Timer tstep;
    if (k <= 1) {
      tok = m.decode(tok);
      last_m = m.last_margin();
      drafter->record_step(1, 1, tstep.ms(), 0);
    } else {
      float reach[8];
      reach[0] = 1.0f;
      for (int j = 1; j < k; j++) reach[j] = reach[j - 1] * pred_p[j];
      int keep = m.verify_step(in_buf, k, out_buf, out_m, reach);
      drafter->record_step(k, keep, tstep.ms(), tier, pred_p);
      spec_steps++;
      drafts_prop += (k - 1);
      drafts_acc += (keep - 1);
      bool stopped = false;
      for (int j = 0; j < keep - 1 && i < n; j++) {
        if (!emit_tok(out_buf[j])) { stopped = true; break; }
        drafter->observe_one(out_buf[j], true, out_m[j]);
      }
      if (stopped) break;
      tok = out_buf[keep - 1];
      last_m = out_m[keep - 1];
    }
  }
  std::string s = dec.flush(); text += s;
  if (!quiet) fwrite(s.data(), 1, s.size(), stdout);
  printf("\n");
  if (spec_steps > 0)
    fprintf(stderr, "decode: %d tokens, %.2f tok/s (spec K=%d, %d steps, drafts %ld/%ld = %.1f%%)\n",
            i, i / (td.ms() / 1e3), spec_k, spec_steps, drafts_acc, drafts_prop,
            drafts_prop ? 100.0 * drafts_acc / drafts_prop : 0.0);
  else
    fprintf(stderr, "decode: %d tokens, %.2f tok/s\n", i, i / (td.ms() / 1e3));
  if (!win.empty()) {
    std::string w; for (size_t k = 0; k < win.size(); k++) { char b[32]; snprintf(b, sizeof b, "%s%.2f", k ? "," : "", win[k]); w += b; }
    fprintf(stderr, "decode windows (tok/s per 64): %s\n", w.c_str());
  }
  std::string out = arg(argc, argv, "--out");
  if (!out.empty()) { std::ofstream f(out); f << text; }
  if (flag(argc, argv, "--stats")) fprintf(stderr, "%s\n", m.stats_report().c_str());
  return 0;
}

// macseek profile --ids corpus.ids [--n 8192] [--decode 64]: prefill n corpus tokens (MACSEEK_CHUNK sized chunks), then
// decode; prints the prefill and decode time split (where does the time go).
int cmd_profile(int argc, char** argv) {
  auto toks = read_ids(arg(argc, argv, "--ids"));
  int n = std::stoi(arg(argc, argv, "--n", "8192"));
  int nd = std::stoi(arg(argc, argv, "--decode", "64"));
  if (n > (int)toks.size()) n = (int)toks.size();
  ms::MemStatus m0 = ms::mem_status();
  ms::ds41::Model m;
  ms::Timer t;
  int32_t tok = m.prefill(toks.data(), n);
  fprintf(stderr, "%s\n", m.prefill_profile().str().c_str());
  m.experts().reset_stats();
  for (int i = 0; i < 4; i++) tok = m.decode(tok);
  m.profile().reset(); m.experts().reset_stats();
  ms::Timer td;
  for (int i = 0; i < nd; i++) tok = m.decode(tok);
  double s = td.ms() / 1e3;
  auto& p = m.profile();
  ms::LayerStats es = m.experts().total_stats();
  int k = std::max(1, p.tokens);
  fprintf(stderr, "decode @%d: %.2f tok/s | per token ms: total %.1f gpu %.1f gpu_wait %.1f expert(cpu path) %.1f io_stall %.1f "
          "encode %.2f engram %.2f | hit %.3f miss %.3f GB/token\n", m.pos(), nd / s, p.total_ms / k, p.gpu_ms / k,
          p.gpu_wait_ms / k, p.expert_ms / k, p.io_stall_ms / k, p.encode_ms / k, p.engram_ms / k, es.hit_rate(), p.io_bytes / 1e9 / k);
  ms::MemStatus m1 = ms::mem_status();
  fprintf(stderr, "mem: %s | swap grew: %s\n", m1.str().c_str(), ms::swap_grew(m0, m1) ? "YES" : "no");
  if (flag(argc, argv, "--stats")) fprintf(stderr, "%s\n", m.stats_report().c_str());
  return 0;
}
