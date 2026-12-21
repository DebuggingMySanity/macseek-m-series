// Unit + Metal 4 GPU parity tests for DeepSeek-V4.1-Flash vision:
//   1. arch_vl_embed, arch_engram_gate (vl_mask), and arch_router_topk_vl (bias_vl) kernels
//   2. Self-contained synthetic 2-layer SigLIP2 mmproj GGUF + ImageIO PNG decode + Metal 4 ViT/Aligner vs CPU FP64 reference
//      + projector-width/buffer-bounds guardrails + pre-decode image budget & HTTP 4xx rejection tests
//   3. Optional real 32-layer mmproj load + golden parity check when $MACSEEK_MODEL / $MACSEEK_MMPROJ is configured
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/env.hpp"
#include "core/metal.hpp"
#include "core/timer.hpp"
#include "gguf/gguf.hpp"
#include "kernels/arch.hpp"
#include "model/ds41.hpp"
#include "model/vision.hpp"
#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

uint16_t f32_to_bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float v;
  memcpy(&v, &u, 4);
  return v;
}

struct SynthTensor {
  std::string name;
  std::vector<uint64_t> ne;  // ggml order
  uint32_t gtype = 0;        // 0 = F32, 30 = BF16
  std::vector<uint8_t> raw;
  std::vector<float> f32;    // dequantized [rows * cols] row-major
};

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
  const uint8_t* p = (const uint8_t*)&v;
  b.insert(b.end(), p, p + 4);
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
  const uint8_t* p = (const uint8_t*)&v;
  b.insert(b.end(), p, p + 8);
}
void write_str(std::vector<uint8_t>& b, const std::string& s) {
  write_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}
void write_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
  write_str(b, k);
  write_u32(b, 4);  // GGUF_TYPE_UINT32
  write_u32(b, v);
}
void write_kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) {
  write_str(b, k);
  write_u32(b, 6);  // GGUF_TYPE_FLOAT32
  uint32_t u;
  memcpy(&u, &v, 4);
  write_u32(b, u);
}

SynthTensor make_tensor(const std::string& name, std::vector<uint64_t> ne, bool as_bf16, uint64_t& seed, float scale) {
  SynthTensor t;
  t.name = name;
  t.ne = ne;
  t.gtype = as_bf16 ? 30u : 0u;
  size_t nel = 1;
  for (uint64_t d : ne) nel *= (size_t)d;
  t.f32.resize(nel);
  if (as_bf16) t.raw.resize(nel * 2);
  else t.raw.resize(nel * 4);
  for (size_t i = 0; i < nel; i++) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    float v = ((float)(int32_t)(seed >> 32) / 2147483648.0f) * scale;
    if (as_bf16) {
      uint16_t bf = f32_to_bf16(v);
      memcpy(t.raw.data() + i * 2, &bf, 2);
      t.f32[i] = bf16_to_f32(bf);
    } else {
      memcpy(t.raw.data() + i * 4, &v, 4);
      t.f32[i] = v;
    }
  }
  return t;
}

std::vector<uint8_t> make_test_image(int w, int h, CFStringRef uti = CFSTR("public.png")) {
  std::vector<uint8_t> rgba((size_t)w * h * 4, 255);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      uint8_t* p = rgba.data() + ((size_t)y * w + x) * 4;
      p[0] = (uint8_t)((x * 255) / std::max(1, w - 1));
      p[1] = (uint8_t)((y * 255) / std::max(1, h - 1));
      p[2] = (uint8_t)(((x ^ y) * 5) & 255);
      p[3] = 255;
    }
  }
  NSMutableData* out = [NSMutableData data];
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGContextRef ctx = CGBitmapContextCreate(rgba.data(), (size_t)w, (size_t)h, 8, (size_t)w * 4, cs,
                                           (CGBitmapInfo)kCGImageAlphaPremultipliedLast | (CGBitmapInfo)kCGBitmapByteOrder32Big);
  CGImageRef img = CGBitmapContextCreateImage(ctx);
  CGImageDestinationRef dst = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)out, uti, 1, nullptr);
  CGImageDestinationAddImage(dst, img, nullptr);
  bool ok = CGImageDestinationFinalize(dst);
  CFRelease(dst);
  CGImageRelease(img);
  CGContextRelease(ctx);
  CGColorSpaceRelease(cs);
  CHECK(ok);
  const uint8_t* bytes = (const uint8_t*)[out bytes];
  return std::vector<uint8_t>(bytes, bytes + [out length]);
}

std::vector<uint8_t> make_test_png(int w, int h) { return make_test_image(w, h, CFSTR("public.png")); }
std::vector<uint8_t> make_test_jpeg(int w, int h) { return make_test_image(w, h, CFSTR("public.jpeg")); }

uint32_t png_crc32(const uint8_t* data, size_t len) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; i++) {
    c ^= data[i];
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (-(int32_t)(c & 1u)));
  }
  return c ^ 0xFFFFFFFFu;
}

void append_be32(std::vector<uint8_t>& b, uint32_t v) {
  b.push_back((uint8_t)((v >> 24) & 0xFFu));
  b.push_back((uint8_t)((v >> 16) & 0xFFu));
  b.push_back((uint8_t)((v >> 8) & 0xFFu));
  b.push_back((uint8_t)(v & 0xFFu));
}

void append_png_chunk(std::vector<uint8_t>& b, const char type[4], const uint8_t* payload, size_t len) {
  append_be32(b, (uint32_t)len);
  const size_t t_off = b.size();
  b.insert(b.end(), type, type + 4);
  if (len > 0) b.insert(b.end(), payload, payload + len);
  append_be32(b, png_crc32(b.data() + t_off, 4 + len));
}

// Tiny (< 70 B) valid PNG container advertising arbitrary (w x h) dimensions in IHDR without pixel payload allocation.
std::vector<uint8_t> make_png_header_bomb(uint32_t w, uint32_t h) {
  std::vector<uint8_t> b = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  std::vector<uint8_t> ihdr;
  append_be32(ihdr, w);
  append_be32(ihdr, h);
  ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // 8-bit RGB, deflate, standard filter, non-interlaced
  append_png_chunk(b, "IHDR", ihdr.data(), ihdr.size());
  const uint8_t idat_min[] = {0x78, 0x9C, 0x63, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01};
  append_png_chunk(b, "IDAT", idat_min, sizeof(idat_min));
  append_png_chunk(b, "IEND", nullptr, 0);
  return b;
}

std::string b64_encode(const uint8_t* data, size_t len) {
  static const char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    uint32_t v = (uint32_t)data[i] << 16;
    if (i + 1 < len) v |= (uint32_t)data[i + 1] << 8;
    if (i + 2 < len) v |= (uint32_t)data[i + 2];
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back(i + 1 < len ? kTab[(v >> 6) & 63] : '=');
    out.push_back(i + 2 < len ? kTab[v & 63] : '=');
  }
  return out;
}

std::string make_data_url(const std::vector<uint8_t>& png_bytes) {
  return "data:image/png;base64," + b64_encode(png_bytes.data(), png_bytes.size());
}

std::unique_ptr<tok::Tokenizer> make_synth_tokenizer() {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "deepseek-v3";
  vd.bos = 0;
  vd.eos = 1;
  vd.tokens.assign((size_t)ds41::kImageTokenId + 1, "");
  vd.types.assign((size_t)ds41::kImageTokenId + 1, tok::kTokUnused);
  auto set_tok = [&](int32_t id, const std::string& text, tok::TokenType ty) {
    vd.tokens[(size_t)id] = text;
    vd.types[(size_t)id] = ty;
  };
  set_tok(0, "<｜begin▁of▁sentence｜>", tok::kTokControl);
  set_tok(1, "<｜end▁of▁sentence｜>", tok::kTokControl);
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    set_tok(2 + b, s, tok::kTokNormal);
  }
  set_tok(258, "<｜System｜>", tok::kTokControl);
  set_tok(259, "<｜User｜>", tok::kTokControl);
  set_tok(260, "<｜Assistant｜>", tok::kTokControl);
  set_tok(261, "<think>", tok::kTokUserDefined);
  set_tok(262, "</think>", tok::kTokUserDefined);
  set_tok(ds41::kImageTokenId, "<｜deepseek_image｜>", tok::kTokUserDefined);
  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  CHECK(tk->init(std::move(vd), &err) && err.empty());
  return tk;
}

struct HttpResp {
  int status = 0;
  std::string body;
};

HttpResp http_post_json(int port, const std::string& path, const std::string& body) {
  HttpResp r;
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  CHECK(connect(fd, (sockaddr*)&a, sizeof(a)) == 0);
  std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                    "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  CHECK(server::send_all(fd, req.data(), req.size()));
  std::string buf;
  char tmp[8192];
  while (true) {
    ssize_t k = recv(fd, tmp, sizeof(tmp), 0);
    if (k <= 0) break;
    buf.append(tmp, (size_t)k);
  }
  close(fd);
  size_t he = buf.find("\r\n\r\n");
  CHECK(he != std::string::npos && he >= 12);
  r.status = atoi(buf.c_str() + 9);
  r.body = buf.substr(he + 4);
  return r;
}

class TestVisionBackend final : public server::Backend {
 public:
  TestVisionBackend(const tok::Tokenizer& tk, ds41::VisionEncoder* ve, int model_dim)
      : tk_(tk), ve_(ve), model_dim_(model_dim) {}
  void set_model_dim(int dim) { model_dim_ = dim; }
  std::string model_id() const override { return "test-vision"; }
  bool prepare_images(const std::vector<json::Value>& image_blocks,
                      const std::vector<int32_t>& raw_ids,
                      std::vector<int32_t>& expanded_ids,
                      std::vector<server::ImageAttachment>& out_atts,
                      std::string* err,
                      int* http_status) override {
    return server::prepare_multimodal_images(ve_, model_dim_, image_blocks, raw_ids, expanded_ids, out_atts, err,
                                             http_status);
  }
  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    std::vector<ds41::VlSpan> spans;
    std::string err;
    if (!server::slice_image_attachments(p.images, 0, (int)prompt.size(), model_dim_, spans, &err))
      return server::Finish::Error;
    if (!ds41::validate_vl_spans(spans.empty() ? nullptr : spans.data(), (int)spans.size(), 0, (int)prompt.size(),
                                 model_dim_, &err))
      return server::Finish::Error;
    for (int32_t id : tk_.encode("ok", false, false)) {
      if (!emit(id)) return server::Finish::Cancelled;
    }
    emit(tk_.eos());
    return server::Finish::Stop;
  }

 private:
  const tok::Tokenizer& tk_;
  ds41::VisionEncoder* ve_ = nullptr;
  int model_dim_ = 0;
};

void cpu_rmsnorm(const double* x, const float* w, double* y, int rows, int dim, double eps) {
  for (int r = 0; r < rows; r++) {
    double ss = 0.0;
    for (int d = 0; d < dim; d++) ss += x[(size_t)r * dim + d] * x[(size_t)r * dim + d];
    const double sc = 1.0 / std::sqrt(ss / dim + eps);
    for (int d = 0; d < dim; d++) y[(size_t)r * dim + d] = x[(size_t)r * dim + d] * sc * (double)w[d];
  }
}

void cpu_gemm(const double* x, const float* w, const float* b, double* y, int n, int rows, int cols, bool acc) {
  for (int i = 0; i < n; i++) {
    for (int r = 0; r < rows; r++) {
      double s = acc ? y[(size_t)i * rows + r] : 0.0;
      const float* wr = w + (size_t)r * cols;
      const double* xi = x + (size_t)i * cols;
      for (int k = 0; k < cols; k++) s += xi[k] * (double)wr[k];
      if (b) s += (double)b[r];
      y[(size_t)i * rows + r] = s;
    }
  }
}

struct SynthBlkIdx {
  size_t ln1, qkv_w, qkv_b, out_w, out_b, ln2, gw, uw, dw;
};

struct SynthTensors {
  std::vector<SynthTensor> ts;
  std::vector<SynthBlkIdx> bi;
  size_t i_pw = 0, i_pb = 0, i_pl = 0, i_m1w = 0, i_m1b = 0, i_m2w = 0, i_m2b = 0, i_st = 0, i_en = 0, i_nl = 0;
};

// Build a self-contained synthetic mmproj GGUF with NL ViT layers, a 3x3 pixel-unshuffle Aligner and delimiters, and
// write it to a temp file. Returns the path (caller unlinks); S.ts holds dequantized weights, S.bi the layer indices.
std::string write_synthetic_mmproj(int NL, int D, int H, int I, int P, int R, int PD, SynthTensors& S) {
  uint64_t seed = 42;
  auto& ts = S.ts;
  auto& bi = S.bi;
  ts.clear();
  bi.clear();
  auto add = [&](const std::string& n, std::vector<uint64_t> ne, bool bf16, float sc) -> size_t {
    ts.push_back(make_tensor(n, ne, bf16, seed, sc));
    return ts.size() - 1;
  };
  const uint64_t uD = (uint64_t)D, uI = (uint64_t)I, uP = (uint64_t)P, uPD = (uint64_t)PD;
  S.i_pw = add("v.patch_embd.weight", {uP, uP, 3, uD}, false, 0.08f);
  S.i_pb = add("v.patch_embd.bias", {uD}, false, 0.05f);
  S.i_pl = add("v.post_ln.weight", {uD}, false, 0.5f);
  S.i_m1w = add("mm.1.weight", {uD * (uint64_t)R * R, uPD}, true, 0.06f);
  S.i_m1b = add("mm.1.bias", {uPD}, false, 0.05f);
  S.i_m2w = add("mm.2.weight", {uPD, uPD}, true, 0.06f);
  S.i_m2b = add("mm.2.bias", {uPD}, false, 0.05f);
  S.i_st = add("v.token_embd.img_start", {uPD}, false, 0.2f);
  S.i_en = add("v.token_embd.img_end", {uPD}, false, 0.2f);
  S.i_nl = add("v.image_newline", {uPD}, false, 0.2f);
  bi.resize(NL);
  for (int l = 0; l < NL; l++) {
    std::string p = "v.blk." + std::to_string(l) + ".";
    bi[l].ln1   = add(p + "ln1.weight", {uD}, false, 0.5f);
    bi[l].qkv_w = add(p + "attn_qkv.weight", {uD, 3 * uD}, true, 0.08f);
    bi[l].qkv_b = add(p + "attn_qkv.bias", {3 * uD}, false, 0.05f);
    bi[l].out_w = add(p + "attn_out.weight", {uD, uD}, true, 0.08f);
    bi[l].out_b = add(p + "attn_out.bias", {uD}, false, 0.05f);
    bi[l].ln2   = add(p + "ln2.weight", {uD}, false, 0.5f);
    bi[l].gw    = add(p + "ffn_gate.weight", {uD, uI}, true, 0.08f);
    bi[l].uw    = add(p + "ffn_up.weight", {uD, uI}, true, 0.08f);
    bi[l].dw    = add(p + "ffn_down.weight", {uI, uD}, true, 0.08f);
  }
  auto bump = [&](size_t idx) {
    for (float& v : ts[idx].f32) v += 1.0f;
    memcpy(ts[idx].raw.data(), ts[idx].f32.data(), ts[idx].f32.size() * 4);
  };
  bump(S.i_pl);
  for (int l = 0; l < NL; l++) { bump(bi[l].ln1); bump(bi[l].ln2); }

  // Serialize minimal GGUF v3 file
  std::vector<uint8_t> gguf;
  gguf.insert(gguf.end(), {'G', 'G', 'U', 'F'});
  write_u32(gguf, 3);
  write_u64(gguf, ts.size());
  write_u64(gguf, 9);
  write_kv_u32(gguf, "clip.vision.block_count", NL);
  write_kv_u32(gguf, "clip.vision.embedding_length", D);
  write_kv_u32(gguf, "clip.vision.attention.head_count", H);
  write_kv_u32(gguf, "clip.vision.feed_forward_length", I);
  write_kv_u32(gguf, "clip.vision.patch_size", P);
  write_kv_u32(gguf, "clip.vision.projection_dim", PD);
  write_kv_u32(gguf, "clip.vision.projector.scale_factor", R);
  write_kv_u32(gguf, "clip.vision.image_min_pixels", 7056);
  write_kv_f32(gguf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);

  uint64_t data_off = 0;
  std::vector<uint64_t> offs(ts.size());
  for (size_t i = 0; i < ts.size(); i++) {
    data_off = (data_off + 31) & ~31ull;
    offs[i] = data_off;
    write_str(gguf, ts[i].name);
    write_u32(gguf, (uint32_t)ts[i].ne.size());
    for (uint64_t d0 : ts[i].ne) write_u64(gguf, d0);
    write_u32(gguf, ts[i].gtype);
    write_u64(gguf, offs[i]);
    data_off += ts[i].raw.size();
  }
  while (gguf.size() % 32 != 0) gguf.push_back(0);
  const size_t base = gguf.size();
  gguf.resize(base + (size_t)data_off, 0);
  for (size_t i = 0; i < ts.size(); i++) {
    memcpy(gguf.data() + base + (size_t)offs[i], ts[i].raw.data(), ts[i].raw.size());
  }

  char tmpl[] = "/tmp/macseek_test_mmproj_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  close(fd);
  std::string tmp_gguf = std::string(tmpl) + ".gguf";
  unlink(tmpl);
  {
    std::ofstream out(tmp_gguf, std::ios::binary);
    out.write((const char*)gguf.data(), (std::streamsize)gguf.size());
  }
  return tmp_gguf;
}

// Self-contained Metal 4 ViT + 3x3 Aligner parity check for an NL-layer synthetic mmproj vs an independent CPU FP64
// reference. Runs on any machine (no model files needed); NL=2 checks the math, NL=32 the full-depth layer loop/arena.
void run_synthetic_parity(int NL) {
  constexpr int D = 128, H = 2, HD = 64, RD = 32, I = 256, P = 14, R = 3, PD = 256;
  constexpr int kPatchDim = 3 * P * P;
  SynthTensors S;
  const std::string tmp_gguf = write_synthetic_mmproj(NL, D, H, I, P, R, PD, S);
  const auto& ts = S.ts;
  const auto& bi = S.bi;
  const size_t i_pw = S.i_pw, i_pb = S.i_pb, i_pl = S.i_pl, i_m1w = S.i_m1w, i_m1b = S.i_m1b, i_m2w = S.i_m2w,
               i_m2b = S.i_m2b, i_st = S.i_st, i_en = S.i_en;
  std::string err;
  auto ve = ds41::VisionEncoder::load(tmp_gguf, &err, false);
  unlink(tmp_gguf.c_str());
  CHECK(ve && err.empty());

  auto png = make_test_png(120, 80);
  std::vector<float> patches;
  int vh = 0, vw = 0, lh = 0, lw = 0;
  CHECK(ve->decode_to_patches(png.data(), png.size(), patches, vh, vw, lh, lw, &err));
  CHECK(vh > 0 && vw > 0 && lh > 0 && lw > 0);

  ds41::EncodedImageSpan span;
  std::vector<float> gpu_raw;
  ve->encode_patches(patches.data(), vh, vw, lh, lw, span, &gpu_raw);

  // Independent CPU FP64 reference
  const int N = vh * vw, M = lh * lw;
  std::vector<double> pat64(patches.begin(), patches.end());
  std::vector<double> x((size_t)N * D), xn((size_t)N * D), qkv((size_t)N * 3 * D);
  cpu_gemm(pat64.data(), ts[i_pw].f32.data(), ts[i_pb].f32.data(), x.data(), N, D, kPatchDim, false);

  std::vector<double> cos_t((size_t)N * RD), sin_t((size_t)N * RD);
  for (int ih = 0; ih < vh; ih++) {
    for (int iw = 0; iw < vw; iw++) {
      const int idx = ih * vw + iw;
      for (int k = 0; k < RD / 2; k++) {
        double inv = 1.0 / std::pow(10000.0, (double)(2 * k) / (double)RD);
        cos_t[(size_t)idx * RD + k]          = std::cos(ih * inv);
        sin_t[(size_t)idx * RD + k]          = std::sin(ih * inv);
        cos_t[(size_t)idx * RD + RD / 2 + k] = std::cos(iw * inv);
        sin_t[(size_t)idx * RD + RD / 2 + k] = std::sin(iw * inv);
      }
    }
  }

  for (int l = 0; l < NL; l++) {
    cpu_rmsnorm(x.data(), ts[bi[l].ln1].f32.data(), xn.data(), N, D, 1e-6);
    cpu_gemm(xn.data(), ts[bi[l].qkv_w].f32.data(), ts[bi[l].qkv_b].f32.data(), qkv.data(), N, 3 * D, D, false);
    std::vector<double> q((size_t)H * N * HD), k((size_t)H * N * HD), v((size_t)H * N * HD), ao((size_t)N * D);
    for (int i = 0; i < N; i++) {
      for (int h = 0; h < H; h++) {
        const double* qr = qkv.data() + (size_t)i * 3 * D + h * HD;
        const double* kr = qkv.data() + (size_t)i * 3 * D + D + h * HD;
        const double* vr = qkv.data() + (size_t)i * 3 * D + 2 * D + h * HD;
        double* qd = q.data() + ((size_t)h * N + i) * HD;
        double* kd = k.data() + ((size_t)h * N + i) * HD;
        double* vd = v.data() + ((size_t)h * N + i) * HD;
        for (int c = 0; c < RD; c++) {
          double cs = cos_t[(size_t)i * RD + c], sn = sin_t[(size_t)i * RD + c];
          qd[c]      = qr[c] * cs - qr[c + RD] * sn;
          qd[c + RD] = qr[c + RD] * cs + qr[c] * sn;
          kd[c]      = kr[c] * cs - kr[c + RD] * sn;
          kd[c + RD] = kr[c + RD] * cs + kr[c] * sn;
        }
        for (int c = 0; c < HD; c++) vd[c] = vr[c];
      }
    }
    const double ascale = 1.0 / std::sqrt((double)HD);
    for (int h = 0; h < H; h++) {
      for (int qi = 0; qi < N; qi++) {
        std::vector<double> sc(N);
        double mx = -INFINITY;
        for (int ki = 0; ki < N; ki++) {
          double dot = 0.0;
          for (int c = 0; c < HD; c++)
            dot += q[((size_t)h * N + qi) * HD + c] * k[((size_t)h * N + ki) * HD + c];
          sc[ki] = dot * ascale;
          mx = std::max(mx, sc[ki]);
        }
        double sm = 0.0;
        for (int ki = 0; ki < N; ki++) { sc[ki] = std::exp(sc[ki] - mx); sm += sc[ki]; }
        for (int c = 0; c < HD; c++) {
          double acc = 0.0;
          for (int ki = 0; ki < N; ki++) acc += (sc[ki] / sm) * v[((size_t)h * N + ki) * HD + c];
          ao[(size_t)qi * D + h * HD + c] = acc;
        }
      }
    }
    cpu_gemm(ao.data(), ts[bi[l].out_w].f32.data(), ts[bi[l].out_b].f32.data(), x.data(), N, D, D, true);
    cpu_rmsnorm(x.data(), ts[bi[l].ln2].f32.data(), xn.data(), N, D, 1e-6);
    std::vector<double> g((size_t)N * I), u((size_t)N * I);
    cpu_gemm(xn.data(), ts[bi[l].gw].f32.data(), nullptr, g.data(), N, I, D, false);
    cpu_gemm(xn.data(), ts[bi[l].uw].f32.data(), nullptr, u.data(), N, I, D, false);
    for (size_t idx = 0; idx < g.size(); idx++) g[idx] = (g[idx] / (1.0 + std::exp(-g[idx]))) * u[idx];
    cpu_gemm(g.data(), ts[bi[l].dw].f32.data(), nullptr, x.data(), N, D, I, true);
  }
  cpu_rmsnorm(x.data(), ts[i_pl].f32.data(), xn.data(), N, D, 1e-6);
  std::vector<double> unf((size_t)M * D * R * R, 0.0);
  for (int oh = 0; oh < lh; oh++) {
    for (int ow = 0; ow < lw; ow++) {
      double* dst = unf.data() + (size_t)(oh * lw + ow) * D * R * R;
      for (int dy = 0; dy < R; dy++) {
        int ih = oh * R + dy;
        if (ih >= vh) continue;
        for (int dx = 0; dx < R; dx++) {
          int iw = ow * R + dx;
          if (iw >= vw) continue;
          for (int c = 0; c < D; c++) dst[c * R * R + dy * R + dx] = xn[(size_t)(ih * vw + iw) * D + c];
        }
      }
    }
  }
  std::vector<double> h1((size_t)M * PD), ref_al((size_t)M * PD);
  cpu_gemm(unf.data(), ts[i_m1w].f32.data(), ts[i_m1b].f32.data(), h1.data(), M, PD, D * R * R, false);
  for (double& v : h1) v = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
  cpu_gemm(h1.data(), ts[i_m2w].f32.data(), ts[i_m2b].f32.data(), ref_al.data(), M, PD, PD, false);

  CHECK(gpu_raw.size() == ref_al.size());
  double dot = 0, na = 0, nb = 0, max_err = 0, max_mag = 0;
  for (size_t i = 0; i < ref_al.size(); i++) {
    double a = gpu_raw[i], b = ref_al[i];
    dot += a * b; na += a * a; nb += b * b;
    max_err = std::max(max_err, std::fabs(a - b));
    max_mag = std::max(max_mag, std::fabs(b));
  }
  double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
  printf("test_vision: Synthetic %d-layer Metal 4 ViT+Aligner vs FP64 ref (N=%d, M=%d): cos=%.8f max_err=%.2e rel=%.2e\n",
         NL, N, M, cos_sim, max_err, max_err / std::max(1.0, max_mag));
  CHECK(cos_sim > 0.999999);
  CHECK(max_err / std::max(1.0, max_mag) < 1e-5);
  CHECK(span.n_tokens == lh * (lw + 1) + 2);
  CHECK(std::fabs(span.embeds[0] - bf16_to_f32(f32_to_bf16(ts[i_st].f32[0]))) < 1e-6f);
  CHECK(std::fabs(span.embeds[(size_t)(span.n_tokens - 1) * PD] - bf16_to_f32(f32_to_bf16(ts[i_en].f32[0]))) < 1e-6f);
}


}  // namespace

int main() {
  auto& d = Device::get();

  // 1. Metal VL kernels (arch_vl_embed, arch_engram_gate vl_mask, arch_router_topk_vl)
  {
    const int N = 5;
    Buffer h = d.alloc((size_t)N * 4 * 5120 * 4, "test.h", true);
    Buffer vl_emb = d.alloc(2 * 5120 * 4, "test.vlemb", true);
    Buffer vl_pos = d.alloc(2 * 4, "test.vlpos", true);
    float* hp = (float*)h.cpu();
    for (int i = 0; i < N * 4 * 5120; i++) hp[i] = 1.0f;
    float* ve = (float*)vl_emb.cpu();
    for (int j = 0; j < 5120; j++) { ve[j] = 3.5f; ve[5120 + j] = -2.25f; }
    int32_t* vp = (int32_t*)vl_pos.cpu();
    vp[0] = 1; vp[1] = 3;

    Enc e;
    arch::encode_vl_embed(e, h, vl_emb, vl_pos, 2, 4);
    e.wait();
    for (int t = 0; t < N; t++) {
      float exp = (t == 1) ? 3.5f : (t == 3) ? -2.25f : 1.0f;
      for (int c = 0; c < 4; c++) {
        CHECK(std::fabs(hp[(t * 4 + c) * 5120 + 0] - exp) < 1e-6f);
        CHECK(std::fabs(hp[(t * 4 + c) * 5120 + 5119] - exp) < 1e-6f);
      }
    }

    Buffer kv = d.alloc((size_t)N * 25600 * 4, "test.ekv", true);
    Buffer w = d.alloc(4 * 5120 * 4, "test.ew", true);
    Buffer gate_out = d.alloc((size_t)N * 4 * 4, "test.egate", true);
    Buffer vmask = d.alloc(N, "test.vmask", true);
    for (int i = 0; i < N * 25600; i++) ((float*)kv.cpu())[i] = 0.5f;
    for (int i = 0; i < 4 * 5120; i++) ((float*)w.cpu())[i] = 1.0f;
    uint8_t* vm = (uint8_t*)vmask.cpu();
    memset(vm, 0, N);
    vm[1] = 1; vm[3] = 1;
    arch::Scratch sc = arch::Scratch::create(16, 4);
    Enc e2;
    arch::encode_engram_gate(e2, h, kv, w, N, sc, gate_out, vmask);
    e2.wait();
    CHECK(((float*)gate_out.cpu())[1 * 4 + 0] == 0.0f);
    CHECK(((float*)gate_out.cpu())[3 * 4 + 2] == 0.0f);
    CHECK(((float*)gate_out.cpu())[0 * 4 + 0] > 0.0f);
    CHECK(std::fabs(hp[(1 * 4 + 0) * 5120 + 17] - 3.5f) < 1e-6f);
    CHECK(std::fabs(hp[(3 * 4 + 3) * 5120 + 99] - (-2.25f)) < 1e-6f);
    CHECK(hp[(0 * 4 + 0) * 5120 + 0] > 1.01f);

    Buffer rlog = d.alloc((size_t)N * 384 * 4, "test.rlog", true);
    Buffer bias = d.alloc(384 * 4, "test.bias", true);
    Buffer bias_vl = d.alloc(384 * 4, "test.bias_vl", true);
    Buffer rids = d.alloc((size_t)N * 6 * 4, "test.rids", true);
    Buffer rw = d.alloc((size_t)N * 6 * 4, "test.rw", true);
    memset(rlog.cpu(), 0, (size_t)N * 384 * 4);
    for (int x = 0; x < 384; x++) {
      ((float*)bias.cpu())[x] = (x == 10) ? 100.0f : 0.0f;
      ((float*)bias_vl.cpu())[x] = (x == 250) ? 100.0f : 0.0f;
    }
    Enc e3;
    arch::encode_router_topk_vl(e3, rlog, bias, bias_vl, vmask, rids, rw, N);
    e3.wait();
    const int* ids = (const int*)rids.cpu();
    CHECK(ids[0 * 6 + 0] == 10);
    CHECK(ids[1 * 6 + 0] == 250);
    CHECK(ids[2 * 6 + 0] == 10);
    CHECK(ids[3 * 6 + 0] == 250);

    d.release(h); d.release(vl_emb); d.release(vl_pos);
    d.release(kv); d.release(w); d.release(gate_out); d.release(vmask);
    d.release(rlog); d.release(bias); d.release(bias_vl); d.release(rids); d.release(rw);
    printf("test_vision: Metal VL kernels (arch_vl_embed, arch_engram_gate vl_mask, arch_router_topk_vl) OK\n");
  }

  // 2. Self-contained synthetic Metal 4 ViT + 3x3 Aligner parity vs CPU FP64 reference at 2 and 32 layers
  //    (runs on any machine; 32 layers exercises the full-depth layer loop and weight arena offsets)
  run_synthetic_parity(2);
  run_synthetic_parity(32);

  // 2a. Synthetic 2-layer encoder reused by the grid/LRU/security/HTTP-guard tests below
  {
    constexpr int P = 14, PD = 256;
    SynthTensors S;
    const std::string tmp_gguf = write_synthetic_mmproj(2, 128, 2, 256, P, 3, PD, S);
    std::string err;
    auto ve = ds41::VisionEncoder::load(tmp_gguf, &err, false);
    auto ve_bad_attach = ds41::VisionEncoder::load(tmp_gguf, &err, false);
    auto ve_good_attach = ds41::VisionEncoder::load(tmp_gguf, &err, false);
    unlink(tmp_gguf.c_str());
    CHECK(ve && ve_bad_attach && ve_good_attach && err.empty());

    auto png = make_test_png(120, 80);

    // 2b. Grid planner aspect-ratio & resolution boundary invariants + LRU cache + JSON security guards
    const std::pair<int, int> dims[] = {{64, 64}, {600, 400}, {1920, 1080}, {3840, 2160}, {7680, 4320}, {2400, 180}, {180, 2400}};
    for (auto [iw, ih] : dims) {
      int glh = 0, glw = 0, gbh = 0, gbw = 0;
      ve->plan_grid(iw, ih, glh, glw, gbh, gbw);
      const int ntok = glh * (glw + 1) + 2;
      CHECK(gbh >= P && gbw >= P && gbh % P == 0 && gbw % P == 0);
      CHECK(glh >= 1 && glw >= 1 && ntok <= ve->max_image_tokens());
    }
    auto sp1 = ve->encode_image_bytes(png.data(), png.size(), &err);
    auto sp2 = ve->encode_image_bytes(png.data(), png.size(), &err);
    CHECK(sp1 && sp1 == sp2);  // exact LRU pointer hit
    auto png_other = make_test_png(96, 96);
    auto sp3 = ve->encode_image_bytes(png_other.data(), png_other.size(), &err);
    CHECK(sp3 && sp3 != sp1);

    // HTTP mode security: reject remote http:// and local file paths when allow_local_file == false
    json::Value jb_http, jb_file;
    CHECK(json::parse(R"({"type":"image_url","image_url":{"url":"http://example.com/a.png"}})", jb_http, &err));
    CHECK(!ve->encode_json_block(jb_http, /*allow_local_file=*/false, &err));
    CHECK(json::parse(R"({"type":"image_url","image_url":{"url":"/etc/hosts"}})", jb_file, &err));
    CHECK(!ve->encode_json_block(jb_file, /*allow_local_file=*/false, &err));

    // Multimodal chat::format_request extraction + raw placeholder injection guard
    json::Value req_ok, req_inj;
    std::string prompt_out;
    std::vector<json::Value> extracted_imgs;
    CHECK(json::parse(R"({
      "messages": [{
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
          {"type": "text", "text": "Compare these two screens."},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}
        ]
      }]
    })", req_ok, &err));
    CHECK(chat::format_request(req_ok, prompt_out, &err, nullptr, &extracted_imgs));
    CHECK(extracted_imgs.size() == 2);

    // Raw <｜deepseek_image｜> inside plain text must be rejected to prevent placeholder desync
    CHECK(json::parse(R"({
      "messages": [{"role": "user", "content": [{"type": "text", "text": "inject <｜deepseek_image｜> token"}]}]
    })", req_inj, &err));
    CHECK(!chat::format_request(req_inj, prompt_out, &err, nullptr, &extracted_imgs));
    printf("test_vision: Grid aspect bounds, LRU cache, HTTP security guards, and multimodal chat template OK\n");

    // 2c. Regression tests: projector width validation, embedding buffer-bounds checks, pre-decode image memory caps,
    //     and end-to-end HTTP 4xx rejection paths
    {
      // (1) Projector width mismatch rejected at model attachment and request prep
      err.clear();
      CHECK(!ve->validate_for_model_dim(5120, &err) && !err.empty());
      err.clear();
      CHECK(ve->validate_for_model_dim(PD, &err) && err.empty());

      std::unique_ptr<ds41::VisionEncoder> attached;
      err.clear();
      CHECK(!ds41::attach_vision_projector(attached, std::move(ve_bad_attach), 5120, &err) && !attached && !err.empty());
      err.clear();
      CHECK(ds41::attach_vision_projector(attached, std::move(ve_good_attach), PD, &err) && attached &&
            attached->proj_dim() == PD);
      attached.reset();

      // (2) Buffer-length bounds checked before slicing (server::slice_image_attachments) and copying (ds41::validate_vl_spans)
      std::vector<float> valid_buf((size_t)4 * PD, 0.25f);
      server::ImageAttachment att_ok;
      att_ok.start = 2;
      att_ok.n_tokens = 4;
      att_ok.embeds = valid_buf.data();
      att_ok.embeds_len = valid_buf.size();
      std::vector<ds41::VlSpan> sliced;
      CHECK(server::slice_image_attachments({att_ok}, /*seg_off=*/3, /*seg_len=*/5, PD, sliced, &err));
      CHECK(sliced.size() == 1 && sliced[0].start == 0 && sliced[0].len == 3 &&
            sliced[0].embeds == valid_buf.data() + PD && sliced[0].embeds_len == (size_t)3 * PD);
      CHECK(ds41::validate_vl_spans(sliced.data(), (int)sliced.size(), /*chunk_offset=*/0, /*chunk_n=*/5, PD, &err));

      server::ImageAttachment att_short = att_ok;
      att_short.embeds_len = valid_buf.size() - 1;  // 1 float short of n_tokens * PD
      err.clear();
      CHECK(!server::slice_image_attachments({att_short}, 0, 8, PD, sliced, &err) && !err.empty());

      server::ImageAttachment att_null = att_ok;
      att_null.embeds = nullptr;
      err.clear();
      CHECK(!server::slice_image_attachments({att_null}, 0, 8, PD, sliced, &err) && !err.empty());

      server::ImageAttachment att_overlap = att_ok;
      att_overlap.start = 5;  // overlaps [2, 6)
      err.clear();
      CHECK(!server::slice_image_attachments({att_ok, att_overlap}, 0, 12, PD, sliced, &err) && !err.empty());

      ds41::VlSpan bad_span{1, 3, valid_buf.data(), (size_t)3 * 5120 - 1};
      err.clear();
      CHECK(!ds41::validate_vl_spans(&bad_span, 1, 0, 8, 5120, &err) && !err.empty());
      ds41::VlSpan null_span{1, 2, nullptr, (size_t)2 * 5120};
      err.clear();
      CHECK(!ds41::validate_vl_spans(&null_span, 1, 0, 8, 5120, &err) && !err.empty());

      // (3) Pre-decode decompression-bomb rejection (20000x20000 = 400 MP IHDR header rejected before pixel allocation)
      const auto bomb_png = make_png_header_bomb(20000, 20000);
      CHECK(bomb_png.size() < 128);
      int hdr_w = 0, hdr_h = 0;
      bool over_budget = false;
      err.clear();
      CHECK(!ve->inspect_image_header(bomb_png.data(), bomb_png.size(), hdr_w, hdr_h, &err, &over_budget));
      CHECK(over_budget && !err.empty());

      std::vector<float> bomb_patches;
      int bvh = 0, bvw = 0, blh = 0, blw = 0;
      over_budget = false;
      err.clear();
      CHECK(!ve->decode_to_patches(bomb_png.data(), bomb_png.size(), bomb_patches, bvh, bvw, blh, blw, &err,
                                   &over_budget));
      CHECK(over_budget && bomb_patches.empty() && !err.empty());

      // (4) Real loopback HTTP server POST /v1/chat/completions 200 / 400 / 413 checks
      const ds41::VisionLimits orig_limits = ve->limits();
      auto tk = make_synth_tokenizer();
      TestVisionBackend be(*tk, ve.get(), PD);
      server::ServerConfig scfg;
      scfg.port = 0;
      server::Server srv(*tk, be, scfg);
      CHECK(srv.start(&err));
      const int port = srv.port();
      CHECK(port > 0);

      auto make_chat_body = [](const std::vector<std::string>& urls) {
        json::Value content = json::Value::array();
        for (const auto& u : urls) {
          json::Value blk = json::Value::object(), iu = json::Value::object();
          blk.set("type", json::Value("image_url"));
          iu.set("url", json::Value(u));
          blk.set("image_url", std::move(iu));
          content.push_back(std::move(blk));
        }
        json::Value txt = json::Value::object();
        txt.set("type", json::Value("text"));
        txt.set("text", json::Value("describe"));
        content.push_back(std::move(txt));
        json::Value msg = json::Value::object();
        msg.set("role", json::Value("user"));
        msg.set("content", std::move(content));
        json::Value msgs = json::Value::array();
        msgs.push_back(std::move(msg));
        json::Value rq = json::Value::object();
        rq.set("messages", std::move(msgs));
        rq.set("thinking_mode", json::Value("chat"));
        return rq.dump();
      };

      const auto png_120x80 = make_test_png(120, 80);    // 9,600 px
      const auto png_120x100 = make_test_png(120, 100);  // 12,000 px
      const auto png_320x240 = make_test_png(320, 240);  // 76,800 px
      const std::string url_120x80 = make_data_url(png_120x80);
      const std::string url_120x100 = make_data_url(png_120x100);
      const std::string url_320x240 = make_data_url(png_320x240);
      const std::string url_bomb = make_data_url(bomb_png);

      // Valid in-budget multimodal request -> 200 OK
      HttpResp r_ok = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80}));
      CHECK(r_ok.status == 200);

      // 400 MP header bomb -> 413 Payload Too Large (rejected before decoding)
      HttpResp r_bomb = http_post_json(port, "/v1/chat/completions", make_chat_body({url_bomb}));
      CHECK(r_bomb.status == 413 && r_bomb.body.find("exceed vision budget") != std::string::npos);

      // Single-image pixel cap & max edge cap (both PNG and JPEG via ImageIO header properties) -> 413 Payload Too Large
      const auto jpg_320x240 = make_test_jpeg(320, 240);
      const std::string url_jpg_320x240 = "data:image/jpeg;base64," + b64_encode(jpg_320x240.data(), jpg_320x240.size());
      ds41::VisionLimits lim = orig_limits;
      lim.max_image_pixels = 50000;
      ve->set_limits(lim);
      HttpResp r_img_px = http_post_json(port, "/v1/chat/completions", make_chat_body({url_320x240}));
      CHECK(r_img_px.status == 413);
      HttpResp r_jpg_px = http_post_json(port, "/v1/chat/completions", make_chat_body({url_jpg_320x240}));
      CHECK(r_jpg_px.status == 413);

      lim = orig_limits;
      lim.max_image_edge = 200;
      ve->set_limits(lim);
      HttpResp r_edge = http_post_json(port, "/v1/chat/completions", make_chat_body({url_320x240}));
      CHECK(r_edge.status == 413);

      // Per-request image count cap -> 413 Payload Too Large
      lim = orig_limits;
      lim.max_images_per_request = 2;
      ve->set_limits(lim);
      HttpResp r_cnt = http_post_json(port, "/v1/chat/completions",
                                      make_chat_body({url_120x80, url_120x80, url_120x80}));
      CHECK(r_cnt.status == 413 && r_cnt.body.find("too many images") != std::string::npos);

      // Per-request cumulative decoded-pixel cap (each image fits max_image_pixels=15000, sum 21600 > 18000,
      // and cached duplicate 12000 + 12000 = 24000 > 18000) -> 413 Payload Too Large
      lim = orig_limits;
      lim.max_image_pixels = 15000;
      lim.max_request_pixels = 18000;
      ve->set_limits(lim);
      HttpResp r_sum1 = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80, url_120x100}));
      CHECK(r_sum1.status == 413);
      HttpResp r_sum2 = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x100, url_120x100}));
      CHECK(r_sum2.status == 413);

      // Compressed byte cap -> 413 Payload Too Large
      lim = orig_limits;
      lim.max_image_bytes = 32;
      ve->set_limits(lim);
      HttpResp r_bytes = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80}));
      CHECK(r_bytes.status == 413);
      ve->set_limits(orig_limits);

      // Malformed / corrupted image payload -> 400 Bad Request
      HttpResp r_bad = http_post_json(port, "/v1/chat/completions",
                                      make_chat_body({"data:image/png;base64,bm90LWEtcG5n"}));
      CHECK(r_bad.status == 400);

      // Incompatible projector width (256 vs model_dim 5120) -> 400 Bad Request
      be.set_model_dim(5120);
      HttpResp r_dim = http_post_json(port, "/v1/chat/completions", make_chat_body({url_120x80}));
      CHECK(r_dim.status == 400 && r_dim.body.find("projection_dim") != std::string::npos);

      srv.stop();
      printf("test_vision: Projector width, buffer bounds, pre-decode image memory caps, and HTTP 400/413 guards OK\n");
    }
  }

  // 3. Optional real 32-layer mmproj discovery + golden parity benchmark (if configured via env)
  const std::string mmproj = ds41::find_mmproj_path(Gguf::default_model_path());
  if (!mmproj.empty() && Gguf::exists(mmproj)) {
    std::string err;
    auto ve = ds41::VisionEncoder::load(mmproj, &err, false);
    CHECK(ve && err.empty());
    int lh = 0, lw = 0, bh = 0, bw = 0;
    ve->plan_grid(600, 400, lh, lw, bh, bw);
    CHECK(lh == 11 && lw == 16 && bh == 448 && bw == 672);
    printf("test_vision: Real 32-layer mmproj loaded (%s) and grid plan OK\n", mmproj.c_str());

    const std::string gdir = env_str("MACSEEK_VISION_GOLDEN_DIR", "");
    if (!gdir.empty()) {
      std::ifstream fp(gdir + "/golden_patches.bin", std::ios::binary);
      std::ifstream fe(gdir + "/golden_embeds.bin", std::ios::binary);
      std::ifstream fi(gdir + "/test_card.png", std::ios::binary | std::ios::ate);
      if (fp && fe && fi) {
        std::vector<float> ref_patches(1536 * 588), ref_embeds(176 * 5120);
        fp.read((char*)ref_patches.data(), (std::streamsize)(ref_patches.size() * 4));
        fe.read((char*)ref_embeds.data(), (std::streamsize)(ref_embeds.size() * 4));

        ds41::EncodedImageSpan span_a;
        std::vector<float> raw_a;
        Timer tv;
        ve->encode_patches(ref_patches.data(), 32, 48, 11, 16, span_a, &raw_a);
        double ms_v = tv.ms();
        double dot = 0, na = 0, nb = 0, max_err = 0, sum_err = 0;
        for (size_t i = 0; i < raw_a.size(); i++) {
          double a = raw_a[i], b = ref_embeds[i], diff = std::fabs(a - b);
          dot += a * b; na += a * a; nb += b * b;
          if (diff > max_err) max_err = diff;
          sum_err += diff;
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
        printf("test_vision: 32-layer ViT+Aligner parity (%.1f ms): cos=%.8f mean_err=%.2e max_err=%.2e\n",
               ms_v, cos_sim, sum_err / raw_a.size(), max_err);
        CHECK(cos_sim > 0.999999);
        CHECK(max_err < 1e-3);
      }
    }
  }
  return 0;
}
