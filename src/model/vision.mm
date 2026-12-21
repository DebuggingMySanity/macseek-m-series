#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "model/vision.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>

#include "core/env.hpp"
#include "core/timer.hpp"
#include "gguf/gguf.hpp"

namespace ms::ds41 {

namespace {

inline size_t align256(size_t v) { return (v + 255) & ~(size_t)255; }

inline float f16_to_f32(uint16_t h) {
  __fp16 fp;
  memcpy(&fp, &h, 2);
  return (float)fp;
}

inline uint16_t f32_to_bf16_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

inline float round_bf16_f32(float v) {
  uint32_t u = (uint32_t)f32_to_bf16_bits(v) << 16;
  memcpy(&v, &u, 4);
  return v;
}

void bf16_to_f32_array(const uint16_t* src, float* dst, size_t n) {
  for (size_t i = 0; i < n; i++) {
    uint32_t u = (uint32_t)src[i] << 16;
    memcpy(&dst[i], &u, 4);
  }
}

void hash128_bytes(const uint8_t* data, size_t len, uint64_t& out_lo, uint64_t& out_hi) {
  uint64_t h1 = 14695981039346656037ull ^ (uint64_t)len;
  uint64_t h2 = 0x9E3779B97F4A7C15ull ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ull);
  for (size_t i = 0; i < len; i++) {
    h1 = (h1 ^ data[i]) * 1099511628211ull;
    h2 = (h2 ^ ((uint64_t)data[i] + (i & 255u))) * 0x94D049BB133111EBull;
    h2 ^= (h2 >> 29);
  }
  out_lo = h1;
  out_hi = h2;
}

bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
  static const int8_t kLut[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  out.clear();
  out.reserve((in.size() * 3) / 4);
  uint32_t val = 0;
  int bits = -8;
  for (unsigned char c : in) {
    int8_t d = kLut[c];
    if (d == -2) continue;  // whitespace
    if (d == -3) break;     // '=' padding
    if (d < 0) return false;
    val = (val << 6) | (uint32_t)d;
    bits += 6;
    if (bits >= 0) {
      out.push_back((uint8_t)((val >> bits) & 0xFFu));
      bits -= 8;
    }
  }
  return !out.empty();
}

// Pillow-compatible Catmull-Rom bicubic filter (a = -0.5)
inline double bicubic_weight(double x) {
  x = std::fabs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

struct ResampleCoeffs {
  int ksize = 0;
  std::vector<int> bounds;    // [out_size * 2]: (xmin, count)
  std::vector<float> kk;      // [out_size * ksize]
};

ResampleCoeffs make_bicubic_coeffs(int in_size, int out_size) {
  ResampleCoeffs c;
  const double scale = (double)in_size / (double)out_size;
  const double filterscale = std::max(1.0, scale);
  const double support = 2.0 * filterscale;
  c.ksize = (int)std::ceil(support) * 2 + 1;
  c.bounds.resize((size_t)out_size * 2);
  c.kk.assign((size_t)out_size * c.ksize, 0.f);
  const double ss = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; xx++) {
    double center = (xx + 0.5) * scale;
    int xmin = std::max(0, (int)(center - support + 0.5));
    int xmax = std::min(in_size, (int)(center + support + 0.5));
    int cnt = std::max(0, xmax - xmin);
    double wsum = 0.0;
    float* k = c.kk.data() + (size_t)xx * c.ksize;
    for (int x = 0; x < cnt; x++) {
      double w = bicubic_weight((x + xmin - center + 0.5) * ss);
      k[x] = (float)w;
      wsum += w;
    }
    if (wsum != 0.0) {
      for (int x = 0; x < cnt; x++) k[x] = (float)(k[x] / wsum);
    }
    c.bounds[xx * 2 + 0] = xmin;
    c.bounds[xx * 2 + 1] = cnt;
  }
  return c;
}

// Separable RGB8 bicubic resize matching PIL.Image.resize(..., BICUBIC)
void resize_rgb_bicubic(const uint8_t* src, int in_w, int in_h, uint8_t* dst, int out_w, int out_h) {
  if (in_w == out_w && in_h == out_h) {
    memcpy(dst, src, (size_t)in_w * in_h * 3);
    return;
  }
  ResampleCoeffs cx = make_bicubic_coeffs(in_w, out_w);
  ResampleCoeffs cy = make_bicubic_coeffs(in_h, out_h);
  std::vector<uint8_t> horiz((size_t)in_h * out_w * 3);
  for (int y = 0; y < in_h; y++) {
    const uint8_t* srow = src + (size_t)y * in_w * 3;
    uint8_t* drow = horiz.data() + (size_t)y * out_w * 3;
    for (int xx = 0; xx < out_w; xx++) {
      const int xmin = cx.bounds[xx * 2 + 0];
      const int cnt = cx.bounds[xx * 2 + 1];
      const float* k = cx.kk.data() + (size_t)xx * cx.ksize;
      float r = 0.f, g = 0.f, b = 0.f;
      for (int i = 0; i < cnt; i++) {
        const uint8_t* p = srow + (size_t)(xmin + i) * 3;
        const float w = k[i];
        r += w * p[0]; g += w * p[1]; b += w * p[2];
      }
      drow[xx * 3 + 0] = (uint8_t)std::clamp((int)std::floor(r + 0.5f), 0, 255);
      drow[xx * 3 + 1] = (uint8_t)std::clamp((int)std::floor(g + 0.5f), 0, 255);
      drow[xx * 3 + 2] = (uint8_t)std::clamp((int)std::floor(b + 0.5f), 0, 255);
    }
  }
  for (int yy = 0; yy < out_h; yy++) {
    const int ymin = cy.bounds[yy * 2 + 0];
    const int cnt = cy.bounds[yy * 2 + 1];
    const float* k = cy.kk.data() + (size_t)yy * cy.ksize;
    uint8_t* drow = dst + (size_t)yy * out_w * 3;
    for (int xx = 0; xx < out_w * 3; xx++) {
      float acc = 0.f;
      for (int i = 0; i < cnt; i++) {
        acc += k[i] * horiz[((size_t)(ymin + i) * out_w * 3) + xx];
      }
      drow[xx] = (uint8_t)std::clamp((int)std::floor(acc + 0.5f), 0, 255);
    }
  }
}

bool read_f32_into(const Gguf& g, const std::string& name, size_t expected_nel, float* dst, std::string* err) {
  const TensorInfo* ti = g.find(name);
  if (!ti) {
    if (err) *err = "mmproj missing tensor: " + name;
    return false;
  }
  if ((size_t)ti->nelements() != expected_nel) {
    if (err) *err = "mmproj tensor size mismatch on " + name;
    return false;
  }
  if (ti->type == GType::F32) {
    if (pread_full(g.fd(ti->split), dst, expected_nel * 4, ti->offset) != (long long)(expected_nel * 4)) {
      if (err) *err = "mmproj read failed on " + name;
      return false;
    }
  } else if (ti->type == GType::BF16 || ti->type == GType::F16) {
    std::vector<uint16_t> tmp(expected_nel);
    if (pread_full(g.fd(ti->split), tmp.data(), expected_nel * 2, ti->offset) != (long long)(expected_nel * 2)) {
      if (err) *err = "mmproj read failed on " + name;
      return false;
    }
    if (ti->type == GType::BF16) bf16_to_f32_array(tmp.data(), dst, expected_nel);
    else for (size_t i = 0; i < expected_nel; i++) dst[i] = f16_to_f32(tmp[i]);
  } else {
    if (err) *err = "mmproj unsupported tensor type on " + name;
    return false;
  }
  return true;
}

bool read_bf16_into(const Gguf& g, const std::string& name, size_t expected_nel, uint16_t* dst, std::string* err) {
  const TensorInfo* ti = g.find(name);
  if (!ti) {
    if (err) *err = "mmproj missing tensor: " + name;
    return false;
  }
  if ((size_t)ti->nelements() != expected_nel) {
    if (err) *err = "mmproj tensor size mismatch on " + name;
    return false;
  }
  if (ti->type == GType::BF16) {
    if (pread_full(g.fd(ti->split), dst, expected_nel * 2, ti->offset) != (long long)(expected_nel * 2)) {
      if (err) *err = "mmproj read failed on " + name;
      return false;
    }
  } else if (ti->type == GType::F32) {
    std::vector<float> tmp(expected_nel);
    if (pread_full(g.fd(ti->split), tmp.data(), expected_nel * 4, ti->offset) != (long long)(expected_nel * 4)) {
      if (err) *err = "mmproj read failed on " + name;
      return false;
    }
    for (size_t i = 0; i < expected_nel; i++) dst[i] = f32_to_bf16_bits(tmp[i]);
  } else if (ti->type == GType::F16) {
    std::vector<uint16_t> tmp(expected_nel);
    if (pread_full(g.fd(ti->split), tmp.data(), expected_nel * 2, ti->offset) != (long long)(expected_nel * 2)) {
      if (err) *err = "mmproj read failed on " + name;
      return false;
    }
    for (size_t i = 0; i < expected_nel; i++) dst[i] = f32_to_bf16_bits(f16_to_f32(tmp[i]));
  } else {
    if (err) *err = "mmproj unsupported tensor type on " + name;
    return false;
  }
  return true;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

std::string find_mmproj_in_dir(const std::string& dir) {
  if (dir.empty()) return "";
  DIR* d = opendir(dir.c_str());
  if (!d) return "";
  std::vector<std::string> cands;
  while (dirent* ent = readdir(d)) {
    std::string n = ent->d_name;
    std::string nl = to_lower_ascii(n);
    if (nl.size() > 5 && nl.substr(nl.size() - 5) == ".gguf" && nl.find("mmproj") != std::string::npos) {
      cands.push_back(n);
    }
  }
  closedir(d);
  std::sort(cands.begin(), cands.end());
  return cands.empty() ? "" : (dir + "/" + cands[0]);
}

struct VisPso {
  void* gemm_f32 = nullptr;
  void* gemm_bf16 = nullptr;
  void* add_bias = nullptr;
  void* rmsnorm = nullptr;
  void* qkv_rope = nullptr;
  void* flash_attn = nullptr;
  void* swiglu = nullptr;
  void* unshuffle = nullptr;
  void* gelu_bias = nullptr;
  void* assemble = nullptr;
  static const VisPso& get() {
    static const VisPso p = [] {
      auto& d = Device::get();
      VisPso r;
      r.gemm_f32   = d.pipeline("vis_gemm_f32_64x64");
      r.gemm_bf16  = d.pipeline("vis_gemm_bf16_64x64");
      r.add_bias   = d.pipeline("vis_add_bias");
      r.rmsnorm    = d.pipeline("vis_rmsnorm");
      r.qkv_rope   = d.pipeline("vis_qkv_rope_split");
      r.flash_attn = d.pipeline("vis_flash_attn");
      r.swiglu     = d.pipeline("vis_swiglu_split");
      r.unshuffle  = d.pipeline("vis_pixel_unshuffle");
      r.gelu_bias  = d.pipeline("vis_gelu_bias");
      r.assemble   = d.pipeline("vis_assemble_span");
      return r;
    }();
    return p;
  }
};

}  // namespace

VisionLimits VisionLimits::from_env() {
  VisionLimits l;
  l.max_images_per_request = (int)std::max<int64_t>(1, env_int("MACSEEK_VISION_MAX_IMAGES", l.max_images_per_request));
  l.max_image_edge = (int)std::max<int64_t>(64, env_int("MACSEEK_VISION_MAX_EDGE", l.max_image_edge));
  l.max_image_pixels = (uint64_t)std::max<int64_t>(4096, env_int("MACSEEK_VISION_MAX_IMAGE_PIXELS", (int64_t)l.max_image_pixels));
  l.max_request_pixels = (uint64_t)std::max<int64_t>(4096, env_int("MACSEEK_VISION_MAX_REQUEST_PIXELS", (int64_t)l.max_request_pixels));
  l.max_image_bytes = (size_t)std::max<int64_t>(4096, env_int("MACSEEK_VISION_MAX_IMAGE_BYTES", (int64_t)l.max_image_bytes));
  return l;
}

VisionEncoder::~VisionEncoder() {
  auto& d = Device::get();
  if (ws_buf_) d.release(ws_buf_);
  if (w_resident_ && w_buf_) d.remove_resident({w_buf_});
  if (w_buf_) d.release(w_buf_);
}

std::string find_mmproj_path(const std::string& model_path) {
  std::string env = env_str("MACSEEK_MMPROJ", "");
  if (!env.empty()) {
    std::string low = to_lower_ascii(env);
    if (low == "none" || low == "0" || low == "off" || low == "false") return "";
    return Gguf::exists(env) ? env : "";
  }
  std::string mdir = env_str("MACSEEK_MODEL_DIR", "");
  if (!mdir.empty()) {
    std::string p = find_mmproj_in_dir(mdir);
    if (!p.empty()) return p;
  }
  size_t sl = model_path.rfind('/');
  if (sl != std::string::npos) {
    std::string p = find_mmproj_in_dir(model_path.substr(0, sl));
    if (!p.empty()) return p;
  }
  return "";
}

std::unique_ptr<VisionEncoder> VisionEncoder::load(const std::string& mmproj_path, std::string* err, bool verbose) {
  if (mmproj_path.empty() || !Gguf::exists(mmproj_path)) {
    if (err) *err = "mmproj file not found: " + mmproj_path;
    return nullptr;
  }
  Timer t;
  Gguf g(mmproj_path);
  auto ve = std::unique_ptr<VisionEncoder>(new VisionEncoder());
  ve->path_ = mmproj_path;
  ve->n_layers_ = (int)g.get_i64("clip.vision.block_count", 32);
  ve->dim_ = (int)g.get_i64("clip.vision.embedding_length", 1024);
  ve->n_heads_ = (int)g.get_i64("clip.vision.attention.head_count", 16);
  ve->inter_dim_ = (int)g.get_i64("clip.vision.feed_forward_length", 2816);
  ve->patch_size_ = (int)g.get_i64("clip.vision.patch_size", 14);
  ve->proj_dim_ = (int)g.get_i64("clip.vision.projection_dim", 5120);
  ve->downsample_ = (int)g.get_i64("clip.vision.projector.scale_factor", 3);
  ve->min_pixels_ = (int)g.get_i64("clip.vision.image_min_pixels", 295936);
  ve->max_n_token_ = 1024;
  ve->eps_ = (float)g.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-6);
  ve->rope_theta_ = 10000.0f;
  ve->limits_ = VisionLimits::from_env();

  if (ve->dim_ <= 0 || ve->dim_ % 128 != 0 || ve->n_heads_ * 64 != ve->dim_ ||
      ve->inter_dim_ <= 0 || ve->inter_dim_ % 64 != 0 || ve->proj_dim_ <= 0 || ve->proj_dim_ % 64 != 0) {
    if (err) *err = "mmproj dimensions unsupported by Metal ViT kernels";
    return nullptr;
  }

  const size_t D = (size_t)ve->dim_;
  const size_t I = (size_t)ve->inter_dim_;
  const size_t P = (size_t)ve->patch_size_;
  const size_t PD = (size_t)ve->proj_dim_;
  const size_t R = (size_t)ve->downsample_;
  const size_t patch_dim = 3 * P * P;
  ve->patch_cols_pad_ = (int)(((patch_dim + 63) / 64) * 64);
  const size_t PC = (size_t)ve->patch_cols_pad_;

  // Single 256-byte-aligned resident Metal weight buffer for all ViT + projector tensors
  size_t total_bytes = 0;
  auto reserve = [&](size_t bytes) -> size_t {
    size_t off = total_bytes;
    total_bytes += align256(bytes);
    return off;
  };
  const size_t off_patch_w = reserve(D * PC * 4);
  const size_t off_patch_b = reserve(D * 4);
  const size_t off_post_ln = reserve(D * 4);
  const size_t off_mm1_w   = reserve(PD * (D * R * R) * 2);
  const size_t off_mm1_b   = reserve(PD * 4);
  const size_t off_mm2_w   = reserve(PD * PD * 2);
  const size_t off_mm2_b   = reserve(PD * 4);
  const size_t off_start   = reserve(PD * 4);
  const size_t off_end     = reserve(PD * 4);
  const size_t off_nl      = reserve(PD * 4);

  struct BlkOff { size_t ln1, qkv_w, qkv_b, out_w, out_b, ln2, gu_w, down_w; };
  std::vector<BlkOff> bo((size_t)ve->n_layers_);
  for (int l = 0; l < ve->n_layers_; l++) {
    bo[(size_t)l].ln1   = reserve(D * 4);
    bo[(size_t)l].qkv_w = reserve(3 * D * D * 2);
    bo[(size_t)l].qkv_b = reserve(3 * D * 4);
    bo[(size_t)l].out_w = reserve(D * D * 2);
    bo[(size_t)l].out_b = reserve(D * 4);
    bo[(size_t)l].ln2   = reserve(D * 4);
    bo[(size_t)l].gu_w  = reserve(2 * I * D * 2);
    bo[(size_t)l].down_w = reserve(D * I * 2);
  }

  auto& dev = Device::get();
  ve->w_buf_ = dev.alloc(total_bytes, "vision.weights", true);
  auto sub = [&](size_t off, size_t bytes) { return ve->w_buf_.sub(off, bytes); };

  ve->patch_w_     = sub(off_patch_w, D * PC * 4);
  ve->patch_b_     = sub(off_patch_b, D * 4);
  ve->post_ln_w_   = sub(off_post_ln, D * 4);
  ve->mm1_w_       = sub(off_mm1_w, PD * (D * R * R) * 2);
  ve->mm1_b_       = sub(off_mm1_b, PD * 4);
  ve->mm2_w_       = sub(off_mm2_w, PD * PD * 2);
  ve->mm2_b_       = sub(off_mm2_b, PD * 4);
  ve->img_start_   = sub(off_start, PD * 4);
  ve->img_end_     = sub(off_end, PD * 4);
  ve->img_newline_ = sub(off_nl, PD * 4);

  {
    std::vector<float> pw_raw(D * patch_dim);
    if (!read_f32_into(g, "v.patch_embd.weight", D * patch_dim, pw_raw.data(), err)) return nullptr;
    float* pw_dst = (float*)ve->patch_w_.cpu();
    memset(pw_dst, 0, D * PC * sizeof(float));
    for (size_t r = 0; r < D; r++) {
      memcpy(pw_dst + r * PC, pw_raw.data() + r * patch_dim, patch_dim * sizeof(float));
    }
  }
  if (!read_f32_into(g, "v.patch_embd.bias", D, (float*)ve->patch_b_.cpu(), err) ||
      !read_f32_into(g, "v.post_ln.weight", D, (float*)ve->post_ln_w_.cpu(), err) ||
      !read_bf16_into(g, "mm.1.weight", PD * (D * R * R), (uint16_t*)ve->mm1_w_.cpu(), err) ||
      !read_f32_into(g, "mm.1.bias", PD, (float*)ve->mm1_b_.cpu(), err) ||
      !read_bf16_into(g, "mm.2.weight", PD * PD, (uint16_t*)ve->mm2_w_.cpu(), err) ||
      !read_f32_into(g, "mm.2.bias", PD, (float*)ve->mm2_b_.cpu(), err) ||
      !read_f32_into(g, "v.token_embd.img_start", PD, (float*)ve->img_start_.cpu(), err) ||
      !read_f32_into(g, "v.token_embd.img_end", PD, (float*)ve->img_end_.cpu(), err) ||
      !read_f32_into(g, "v.image_newline", PD, (float*)ve->img_newline_.cpu(), err)) {
    return nullptr;
  }

  ve->blocks_.resize((size_t)ve->n_layers_);
  for (int l = 0; l < ve->n_layers_; l++) {
    auto& B = ve->blocks_[(size_t)l];
    const auto& o = bo[(size_t)l];
    B.ln1_w     = sub(o.ln1, D * 4);
    B.qkv_w     = sub(o.qkv_w, 3 * D * D * 2);
    B.qkv_b     = sub(o.qkv_b, 3 * D * 4);
    B.out_w     = sub(o.out_w, D * D * 2);
    B.out_b     = sub(o.out_b, D * 4);
    B.ln2_w     = sub(o.ln2, D * 4);
    B.gate_up_w = sub(o.gu_w, 2 * I * D * 2);
    B.down_w    = sub(o.down_w, D * I * 2);

    const std::string pre = "v.blk." + std::to_string(l) + ".";
    uint16_t* gu = (uint16_t*)B.gate_up_w.cpu();
    if (!read_f32_into(g, pre + "ln1.weight", D, (float*)B.ln1_w.cpu(), err) ||
        !read_bf16_into(g, pre + "attn_qkv.weight", 3 * D * D, (uint16_t*)B.qkv_w.cpu(), err) ||
        !read_f32_into(g, pre + "attn_qkv.bias", 3 * D, (float*)B.qkv_b.cpu(), err) ||
        !read_bf16_into(g, pre + "attn_out.weight", D * D, (uint16_t*)B.out_w.cpu(), err) ||
        !read_f32_into(g, pre + "attn_out.bias", D, (float*)B.out_b.cpu(), err) ||
        !read_f32_into(g, pre + "ln2.weight", D, (float*)B.ln2_w.cpu(), err) ||
        !read_bf16_into(g, pre + "ffn_gate.weight", I * D, gu, err) ||
        !read_bf16_into(g, pre + "ffn_up.weight", I * D, gu + I * D, err) ||
        !read_bf16_into(g, pre + "ffn_down.weight", D * I, (uint16_t*)B.down_w.cpu(), err)) {
      return nullptr;
    }
  }
  ve->w_resident_ = dev.add_resident({ve->w_buf_});
  (void)VisPso::get();  // pre-warm vision Metal pipelines at startup

  if (verbose) {
    fprintf(stderr, "macseek: vision projector loaded (%d layers, dim %d -> %d, %.2f GiB Metal resident) in %.0f ms\n",
            ve->n_layers_, ve->dim_, ve->proj_dim_, total_bytes / 1073741824.0, t.ms());
  }
  return ve;
}

bool VisionEncoder::validate_for_model_dim(int model_dim, std::string* err) const {
  if (model_dim <= 0 || proj_dim_ != model_dim) {
    if (err) {
      *err = "mmproj projection_dim (" + std::to_string(proj_dim_) +
             ") does not match model dim (" + std::to_string(model_dim) + ")";
    }
    return false;
  }
  return true;
}

bool attach_vision_projector(std::unique_ptr<VisionEncoder>& dst, std::unique_ptr<VisionEncoder> cand, int model_dim,
                             std::string* err) {
  if (!cand) {
    dst.reset();
    return false;
  }
  if (!cand->validate_for_model_dim(model_dim, err)) {
    dst.reset();
    return false;
  }
  dst = std::move(cand);
  return true;
}

bool VisionEncoder::inspect_image_header(const uint8_t* bytes, size_t len, int& width, int& height,
                                         std::string* err, bool* over_budget) const {
  if (over_budget) *over_budget = false;
  width = 0;
  height = 0;
  if (!bytes || len == 0) {
    if (err) *err = "empty image buffer";
    return false;
  }
  if (len > limits_.max_image_bytes) {
    if (over_budget) *over_budget = true;
    if (err) {
      *err = "compressed image size (" + std::to_string(len) +
             " B) exceeds vision limit (" + std::to_string(limits_.max_image_bytes) + " B)";
    }
    return false;
  }
  auto check_dims = [&](int64_t w, int64_t h) -> bool {
    if (w <= 0 || h <= 0) {
      if (err) *err = "image header has invalid dimensions";
      return false;
    }
    if (w > limits_.max_image_edge || h > limits_.max_image_edge ||
        (uint64_t)w > limits_.max_image_pixels / (uint64_t)h) {
      if (over_budget) *over_budget = true;
      if (err) {
        *err = "image dimensions (" + std::to_string(w) + "x" + std::to_string(h) +
               ") exceed vision budget (" + std::to_string(limits_.max_image_edge) + " max edge, " +
               std::to_string(limits_.max_image_pixels) + " max pixels)";
      }
      return false;
    }
    return true;
  };
  // Fast raw container header pre-check (catches extreme PNG IHDR / GIF LSD decompression bombs before ImageIO opens them).
  if (len >= 24 && memcmp(bytes, "\x89PNG\r\n\x1a\n", 8) == 0 && memcmp(bytes + 12, "IHDR", 4) == 0) {
    auto be32 = [](const uint8_t* p) -> uint32_t {
      return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
    };
    if (!check_dims((int64_t)be32(bytes + 16), (int64_t)be32(bytes + 20))) return false;
  } else if (len >= 10 && (memcmp(bytes, "GIF87a", 6) == 0 || memcmp(bytes, "GIF89a", 6) == 0)) {
    const int64_t gw = (int64_t)(bytes[6] | ((uint32_t)bytes[7] << 8));
    const int64_t gh = (int64_t)(bytes[8] | ((uint32_t)bytes[9] << 8));
    if (!check_dims(gw, gh)) return false;
  }
  int64_t w64 = 0, h64 = 0;
  @autoreleasepool {
    NSDictionary* src_opts = @{(id)kCGImageSourceShouldCache : @NO};
    CFDataRef cf_data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, bytes, (CFIndex)len, kCFAllocatorNull);
    if (!cf_data) {
      if (err) *err = "CFDataCreate failed";
      return false;
    }
    CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, (__bridge CFDictionaryRef)src_opts);
    CFRelease(cf_data);
    if (!src) {
      if (err) *err = "unsupported or corrupted image data";
      return false;
    }
    if (CGImageSourceGetCount(src) < 1) {
      CFRelease(src);
      if (err) *err = "unsupported or empty image container";
      return false;
    }
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, (__bridge CFDictionaryRef)src_opts);
    CFRelease(src);
    if (!props) {
      if (err) *err = "failed to inspect image header dimensions";
      return false;
    }
    NSDictionary* dict = (__bridge NSDictionary*)props;
    NSNumber* nw = dict[(id)kCGImagePropertyPixelWidth];
    NSNumber* nh = dict[(id)kCGImagePropertyPixelHeight];
    if ([nw isKindOfClass:[NSNumber class]]) w64 = [nw longLongValue];
    if ([nh isKindOfClass:[NSNumber class]]) h64 = [nh longLongValue];
    CFRelease(props);
  }
  if (!check_dims(w64, h64)) return false;
  width = (int)w64;
  height = (int)h64;
  return true;
}

void VisionEncoder::plan_grid(int width, int height, int& n_llm_h, int& n_llm_w, int& best_h, int& best_w) const {
  const int p = patch_size_;
  const int r = downsample_;
  int w = width, h = height;
  if (w > 0 && h > 0 && (int64_t)w * (int64_t)h < (int64_t)min_pixels_) {
    const double ratio = std::sqrt((double)min_pixels_ / ((double)w * (double)h));
    w = (int)(w * ratio);
    h = (int)(h * ratio);
  }
  best_w = ((w + p - 1) / p) * p;
  best_h = ((h + p - 1) / p) * p;
  auto llm_grid = [&](int bh, int bw, int& lh, int& lw) {
    lh = ((bh / p) + r - 1) / r;
    lw = ((bw / p) + r - 1) / r;
  };
  auto num_tok = [](int lh, int lw) { return lh * (lw + 1) + 2; };
  llm_grid(best_h, best_w, n_llm_h, n_llm_w);
  if (num_tok(n_llm_h, n_llm_w) > max_n_token_) {
    const double asp = (double)h / (double)w;
    const double max_w_f = std::sqrt((double)(max_n_token_ - 2) / asp + 0.25) - 0.5;
    const double max_h_f = max_w_f * asp;
    const int cell = p * r;
    if (max_w_f < 1.0) {
      best_h = ((max_n_token_ - 2) / 2) * cell;
      best_w = cell;
    } else if (max_h_f < 1.0) {
      best_h = cell;
      best_w = (max_n_token_ - 3) * cell;
    } else {
      const double beta = std::min(std::floor(max_w_f) * cell / (double)w, std::floor(max_h_f) * cell / (double)h);
      best_h = (int)std::floor((double)h * beta / p) * p;
      best_w = (int)std::floor((double)w * beta / p) * p;
    }
    llm_grid(best_h, best_w, n_llm_h, n_llm_w);
  }
}

bool VisionEncoder::decode_to_patches(const uint8_t* bytes, size_t len, std::vector<float>& patches, int& n_vit_h,
                                      int& n_vit_w, int& n_llm_h, int& n_llm_w, std::string* err,
                                      bool* over_budget, int* out_orig_w, int* out_orig_h,
                                      uint64_t max_pixels_cap) const {
  int hdr_w = 0, hdr_h = 0;
  if (!inspect_image_header(bytes, len, hdr_w, hdr_h, err, over_budget)) return false;
  const uint64_t eff_max_pixels =
      max_pixels_cap > 0 ? std::min(limits_.max_image_pixels, max_pixels_cap) : limits_.max_image_pixels;
  if ((uint64_t)hdr_w > eff_max_pixels / (uint64_t)hdr_h) {
    if (over_budget) *over_budget = true;
    if (err) {
      *err = "image dimensions (" + std::to_string(hdr_w) + "x" + std::to_string(hdr_h) +
             ") exceed remaining request pixel budget";
    }
    return false;
  }

  int orig_w = 0, orig_h = 0;
  std::vector<uint8_t> rgb;
  @autoreleasepool {
    NSDictionary* dec_opts = @{
      (id)kCGImageSourceShouldCache : @NO,
      (id)kCGImageSourceShouldCacheImmediately : @NO,
    };
    CFDataRef cf_data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, bytes, (CFIndex)len, kCFAllocatorNull);
    if (!cf_data) {
      if (err) *err = "CFDataCreate failed";
      return false;
    }
    CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, (__bridge CFDictionaryRef)dec_opts);
    CFRelease(cf_data);
    if (!src) {
      if (err) *err = "unsupported or corrupted image data";
      return false;
    }
    CGImageRef cg = CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)dec_opts);
    CFRelease(src);
    if (!cg) {
      if (err) *err = "failed to decode image frame";
      return false;
    }
    orig_w = (int)CGImageGetWidth(cg);
    orig_h = (int)CGImageGetHeight(cg);
    if (orig_w <= 0 || orig_h <= 0) {
      CGImageRelease(cg);
      if (err) *err = "decoded image has invalid dimensions";
      return false;
    }
    if (orig_w > limits_.max_image_edge || orig_h > limits_.max_image_edge ||
        (uint64_t)orig_w > eff_max_pixels / (uint64_t)orig_h) {
      CGImageRelease(cg);
      if (over_budget) *over_budget = true;
      if (err) {
        *err = "decoded image dimensions (" + std::to_string(orig_w) + "x" + std::to_string(orig_h) +
               ") exceed vision budget";
      }
      return false;
    }
    std::vector<uint8_t> rgba((size_t)orig_w * orig_h * 4, 0);  // zero-filled = black background for alpha->RGB
    CGColorSpaceRef img_cs = CGImageGetColorSpace(cg);
    CGColorSpaceRef cs = (img_cs && CGColorSpaceGetNumberOfComponents(img_cs) == 3)
                             ? CGColorSpaceRetain(img_cs)
                             : CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), (size_t)orig_w, (size_t)orig_h, 8, (size_t)orig_w * 4, cs,
        (CGBitmapInfo)kCGImageAlphaPremultipliedLast | (CGBitmapInfo)kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) {
      CGImageRelease(cg);
      if (err) *err = "CGBitmapContextCreate failed";
      return false;
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, orig_w, orig_h), cg);
    CGContextRelease(ctx);
    CGImageRelease(cg);
    rgb.resize((size_t)orig_w * orig_h * 3);
    for (size_t i = 0, np = (size_t)orig_w * orig_h; i < np; i++) {
      rgb[i * 3 + 0] = rgba[i * 4 + 0];
      rgb[i * 3 + 1] = rgba[i * 4 + 1];
      rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
  }

  if (out_orig_w) *out_orig_w = orig_w;
  if (out_orig_h) *out_orig_h = orig_h;
  int best_h = 0, best_w = 0;
  plan_grid(orig_w, orig_h, n_llm_h, n_llm_w, best_h, best_w);
  const int p = patch_size_;
  n_vit_h = best_h / p;
  n_vit_w = best_w / p;

  // Exact PIL.ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127), centering=(0.5, 0.5))
  const double im_ratio = (double)orig_w / (double)orig_h;
  const double dst_ratio = (double)best_w / (double)best_h;
  int r_w = best_w, r_h = best_h;
  if (im_ratio != dst_ratio) {
    if (im_ratio > dst_ratio) r_h = std::max(1, (int)std::lround((double)orig_h / (double)orig_w * (double)best_w));
    else r_w = std::max(1, (int)std::lround((double)orig_w / (double)orig_h * (double)best_h));
  }
  std::vector<uint8_t> resized((size_t)r_w * r_h * 3);
  resize_rgb_bicubic(rgb.data(), orig_w, orig_h, resized.data(), r_w, r_h);
  std::vector<uint8_t>().swap(rgb);  // release full-resolution RGB buffer before allocating canvas + patches

  std::vector<uint8_t> canvas((size_t)best_w * best_h * 3, 127);
  const int off_x = r_w != best_w ? (int)std::lround((best_w - r_w) * 0.5) : 0;
  const int off_y = r_w == best_w && r_h != best_h ? (int)std::lround((best_h - r_h) * 0.5) : 0;
  for (int y = 0; y < r_h; y++) {
    const int dy = y + off_y;
    if (dy < 0 || dy >= best_h) continue;
    const int copy_x0 = std::max(0, -off_x);
    const int copy_x1 = std::min(r_w, best_w - off_x);
    if (copy_x1 > copy_x0) {
      memcpy(canvas.data() + ((size_t)dy * best_w + (off_x + copy_x0)) * 3,
             resized.data() + ((size_t)y * r_w + copy_x0) * 3,
             (size_t)(copy_x1 - copy_x0) * 3);
    }
  }

  // Normalize ((x / 255) - 0.5) / 0.5, round to BF16 (matching image_processor.py .to(torch.bfloat16)),
  // and rearrange to [n_vit_h * n_vit_w, 3 * p * p] in (c, py, px) order.
  const int n_patches = n_vit_h * n_vit_w;
  const int patch_dim = 3 * p * p;
  patches.resize((size_t)n_patches * patch_dim);
  for (int ih = 0; ih < n_vit_h; ih++) {
    for (int iw = 0; iw < n_vit_w; iw++) {
      float* dst = patches.data() + (size_t)(ih * n_vit_w + iw) * patch_dim;
      for (int c = 0; c < 3; c++) {
        for (int py = 0; py < p; py++) {
          const uint8_t* srow = canvas.data() + ((size_t)(ih * p + py) * best_w + (size_t)(iw * p)) * 3;
          float* drow = dst + (c * p + py) * p;
          for (int px = 0; px < p; px++) {
            float v = ((float)srow[px * 3 + c] / 255.0f - 0.5f) / 0.5f;
            drow[px] = round_bf16_f32(v);
          }
        }
      }
    }
  }
  return true;
}

void VisionEncoder::encode_patches(const float* patches, int n_vit_h, int n_vit_w, int n_llm_h, int n_llm_w,
                                   EncodedImageSpan& span_out, std::vector<float>* raw_aligner_out) const {
  std::lock_guard<std::mutex> lk(exec_mu_);
  const int N = n_vit_h * n_vit_w;
  const int M = n_llm_h * n_llm_w;
  const int n_tokens = n_llm_h * (n_llm_w + 1) + 2;
  const int D = dim_;
  const int H = n_heads_;
  const int HD = D / H;          // 64
  const int RD = HD / 2;         // 32
  const int I = inter_dim_;      // 2816
  const int P = patch_size_;     // 14
  const int R = downsample_;     // 3
  const int PD = proj_dim_;      // 5120
  const int patch_dim = 3 * P * P;
  const int PC = patch_cols_pad_;
  const int unf_dim = D * R * R;

  // Partition reusable shared Metal workspace
  size_t ws_bytes = 0;
  auto ws_res = [&](size_t bytes) -> size_t {
    size_t off = ws_bytes;
    ws_bytes += align256(bytes);
    return off;
  };
  const size_t o_patches  = ws_res((size_t)N * PC * 4);
  const size_t o_cos      = ws_res((size_t)N * RD * 4);
  const size_t o_sin      = ws_res((size_t)N * RD * 4);
  const size_t o_x        = ws_res((size_t)N * D * 4);
  const size_t o_xn       = ws_res((size_t)N * D * 4);
  const size_t o_qkv      = ws_res((size_t)N * 3 * D * 4);
  const size_t o_q        = ws_res((size_t)H * N * HD * 4);
  const size_t o_k        = ws_res((size_t)H * N * HD * 4);
  const size_t o_v        = ws_res((size_t)H * N * HD * 4);
  const size_t o_attn_cat = ws_res((size_t)N * D * 4);
  const size_t o_gu       = ws_res((size_t)N * 2 * I * 4);
  const size_t o_act      = ws_res((size_t)N * I * 4);
  const size_t o_unf      = ws_res((size_t)M * unf_dim * 4);
  const size_t o_h1       = ws_res((size_t)M * PD * 4);
  const size_t o_aligned  = ws_res((size_t)M * PD * 4);
  const size_t o_span     = ws_res((size_t)n_tokens * PD * 4);

  if (ws_buf_.size < ws_bytes) {
    auto& dev = Device::get();
    if (ws_buf_) dev.release(ws_buf_);
    ws_buf_ = dev.alloc(ws_bytes, "vision.scratch", true);
  }
  auto ws = [&](size_t off, size_t bytes) { return ws_buf_.sub(off, bytes); };
  const Buffer b_patches  = ws(o_patches, (size_t)N * PC * 4);
  const Buffer b_cos      = ws(o_cos, (size_t)N * RD * 4);
  const Buffer b_sin      = ws(o_sin, (size_t)N * RD * 4);
  const Buffer b_x        = ws(o_x, (size_t)N * D * 4);
  const Buffer b_xn       = ws(o_xn, (size_t)N * D * 4);
  const Buffer b_qkv      = ws(o_qkv, (size_t)N * 3 * D * 4);
  const Buffer b_q        = ws(o_q, (size_t)H * N * HD * 4);
  const Buffer b_k        = ws(o_k, (size_t)H * N * HD * 4);
  const Buffer b_v        = ws(o_v, (size_t)H * N * HD * 4);
  const Buffer b_attn_cat = ws(o_attn_cat, (size_t)N * D * 4);
  const Buffer b_gu       = ws(o_gu, (size_t)N * 2 * I * 4);
  const Buffer b_act      = ws(o_act, (size_t)N * I * 4);
  const Buffer b_unf      = ws(o_unf, (size_t)M * unf_dim * 4);
  const Buffer b_h1       = ws(o_h1, (size_t)M * PD * 4);
  const Buffer b_aligned  = ws(o_aligned, (size_t)M * PD * 4);
  const Buffer b_span     = ws(o_span, (size_t)n_tokens * PD * 4);

  // Stage padded patches [N, PC] and tiny 2D RoPE cos/sin [N, 32] into shared GPU memory
  {
    float* pp = (float*)b_patches.cpu();
    for (int i = 0; i < N; i++) {
      memcpy(pp + (size_t)i * PC, patches + (size_t)i * patch_dim, (size_t)patch_dim * sizeof(float));
      memset(pp + (size_t)i * PC + patch_dim, 0, (size_t)(PC - patch_dim) * sizeof(float));
    }
    const int half_rd = RD / 2;  // 16
    float inv_freq[16];
    for (int k = 0; k < half_rd; k++) {
      inv_freq[k] = 1.0f / std::pow(rope_theta_, (float)(2 * k) / (float)RD);
    }
    float* cos_p = (float*)b_cos.cpu();
    float* sin_p = (float*)b_sin.cpu();
    for (int ih = 0; ih < n_vit_h; ih++) {
      for (int iw = 0; iw < n_vit_w; iw++) {
        const int idx = ih * n_vit_w + iw;
        float* cs = cos_p + (size_t)idx * RD;
        float* sn = sin_p + (size_t)idx * RD;
        for (int k = 0; k < half_rd; k++) {
          const float fh = (float)ih * inv_freq[k];
          const float fw = (float)iw * inv_freq[k];
          cs[k] = std::cos(fh);           sn[k] = std::sin(fh);
          cs[half_rd + k] = std::cos(fw); sn[half_rd + k] = std::sin(fw);
        }
      }
    }
  }

  const auto& pso = VisPso::get();
  Enc e;

  auto gemm = [&](void* pipe, const Buffer& W, const Buffer& X, const Buffer& Y, int n, int rows, int cols, bool acc) {
    struct { uint32_t n, rows, cols, acc; } args{(uint32_t)n, (uint32_t)rows, (uint32_t)cols, acc ? 1u : 0u};
    e.set_pipeline(pipe);
    e.set_buffer(0, W);
    e.set_buffer(1, X);
    e.set_buffer(2, Y);
    e.set_value(3, args);
    e.set_threadgroup_memory(0, 64 * 32 * sizeof(float));
    e.dispatch_groups((uint32_t)((rows + 63) / 64), (uint32_t)((n + 63) / 64), 1, 128);
  };
  auto add_bias = [&](const Buffer& Y, const Buffer& bias, int n, int cols) {
    struct { uint32_t n, cols4; } args{(uint32_t)n, (uint32_t)(cols / 4)};
    e.set_pipeline(pso.add_bias);
    e.set_buffer(0, Y);
    e.set_buffer(1, bias);
    e.set_value(2, args);
    e.dispatch_threads((uint32_t)(cols / 4), (uint32_t)n, 1, 64, 4);
  };
  auto rmsnorm = [&](const Buffer& X, const Buffer& W, const Buffer& Y, int rows, int dim) {
    struct { uint32_t rows, dim; float eps; } args{(uint32_t)rows, (uint32_t)dim, eps_};
    e.set_pipeline(pso.rmsnorm);
    e.set_buffer(0, X);
    e.set_buffer(1, W);
    e.set_buffer(2, Y);
    e.set_value(3, args);
    e.dispatch_groups((uint32_t)((rows + 3) / 4), 1, 1, 128);
  };

  // 1. PatchEmbed: x [N, D] = patches [N, PC] @ patch_w_^T + patch_b_
  gemm(pso.gemm_f32, patch_w_, b_patches, b_x, N, D, PC, false);
  e.barrier();
  add_bias(b_x, patch_b_, N, D);
  e.barrier();

  // 2. 32 ViT Blocks (single command buffer)
  const float attn_scale = 1.0f / std::sqrt((float)HD);
  for (int l = 0; l < n_layers_; l++) {
    const auto& B = blocks_[(size_t)l];
    rmsnorm(b_x, B.ln1_w, b_xn, N, D);
    e.barrier();

    gemm(pso.gemm_bf16, B.qkv_w, b_xn, b_qkv, N, 3 * D, D, false);
    e.barrier();

    {
      struct { uint32_t N, H, D; } qargs{(uint32_t)N, (uint32_t)H, (uint32_t)D};
      e.set_pipeline(pso.qkv_rope);
      e.set_buffer(0, b_qkv);
      e.set_buffer(1, B.qkv_b);
      e.set_buffer(2, b_cos);
      e.set_buffer(3, b_sin);
      e.set_buffer(4, b_q);
      e.set_buffer(5, b_k);
      e.set_buffer(6, b_v);
      e.set_value(7, qargs);
      e.dispatch_threads((uint32_t)N, (uint32_t)H, 1, 32, 4);
    }
    e.barrier();

    {
      struct { uint32_t N, H; float scale; } aargs{(uint32_t)N, (uint32_t)H, attn_scale};
      e.set_pipeline(pso.flash_attn);
      e.set_buffer(0, b_q);
      e.set_buffer(1, b_k);
      e.set_buffer(2, b_v);
      e.set_buffer(3, b_attn_cat);
      e.set_value(4, aargs);
      e.dispatch_groups((uint32_t)((N + 63) / 64), (uint32_t)H, 1, 128);
    }
    e.barrier();

    gemm(pso.gemm_bf16, B.out_w, b_attn_cat, b_x, N, D, D, true);
    e.barrier();
    add_bias(b_x, B.out_b, N, D);
    e.barrier();

    rmsnorm(b_x, B.ln2_w, b_xn, N, D);
    e.barrier();

    gemm(pso.gemm_bf16, B.gate_up_w, b_xn, b_gu, N, 2 * I, D, false);
    e.barrier();

    {
      struct { uint32_t N, I4; } sargs{(uint32_t)N, (uint32_t)(I / 4)};
      e.set_pipeline(pso.swiglu);
      e.set_buffer(0, b_gu);
      e.set_buffer(1, b_act);
      e.set_value(2, sargs);
      e.dispatch_threads((uint32_t)(I / 4), (uint32_t)N, 1, 64, 4);
    }
    e.barrier();

    gemm(pso.gemm_bf16, B.down_w, b_act, b_x, N, D, I, true);
    e.barrier();
  }

  // 3. Final ViT RMSNorm
  rmsnorm(b_x, post_ln_w_, b_xn, N, D);
  e.barrier();

  // 4. Aligner: 3x3 pixel-unshuffle -> Linear(9216, 5120) -> GELU+bias -> Linear(5120, 5120)+bias -> span assembly
  {
    struct { uint32_t vh, vw, lh, lw, D, R; } uargs{
        (uint32_t)n_vit_h, (uint32_t)n_vit_w, (uint32_t)n_llm_h, (uint32_t)n_llm_w, (uint32_t)D, (uint32_t)R};
    e.set_pipeline(pso.unshuffle);
    e.set_buffer(0, b_xn);
    e.set_buffer(1, b_unf);
    e.set_value(2, uargs);
    e.dispatch_threads((uint32_t)D, (uint32_t)M, 1, 64, 4);
  }
  e.barrier();

  gemm(pso.gemm_bf16, mm1_w_, b_unf, b_h1, M, PD, unf_dim, false);
  e.barrier();

  {
    struct { uint32_t n, cols4; } gargs{(uint32_t)M, (uint32_t)(PD / 4)};
    e.set_pipeline(pso.gelu_bias);
    e.set_buffer(0, b_h1);
    e.set_buffer(1, mm1_b_);
    e.set_value(2, gargs);
    e.dispatch_threads((uint32_t)(PD / 4), (uint32_t)M, 1, 64, 4);
  }
  e.barrier();

  gemm(pso.gemm_bf16, mm2_w_, b_h1, b_aligned, M, PD, PD, false);
  e.barrier();
  add_bias(b_aligned, mm2_b_, M, PD);
  e.barrier();

  {
    struct { uint32_t lh, lw, n_tok, pd4; } spargs{
        (uint32_t)n_llm_h, (uint32_t)n_llm_w, (uint32_t)n_tokens, (uint32_t)(PD / 4)};
    e.set_pipeline(pso.assemble);
    e.set_buffer(0, b_aligned);
    e.set_buffer(1, img_start_);
    e.set_buffer(2, img_newline_);
    e.set_buffer(3, img_end_);
    e.set_buffer(4, b_span);
    e.set_value(5, spargs);
    e.dispatch_threads((uint32_t)(PD / 4), (uint32_t)n_tokens, 1, 64, 4);
  }
  e.wait();

  if (raw_aligner_out) {
    raw_aligner_out->resize((size_t)M * PD);
    memcpy(raw_aligner_out->data(), b_aligned.cpu(), (size_t)M * PD * sizeof(float));
  }
  span_out.n_vit_h = n_vit_h;
  span_out.n_vit_w = n_vit_w;
  span_out.n_llm_h = n_llm_h;
  span_out.n_llm_w = n_llm_w;
  span_out.n_tokens = n_tokens;
  span_out.proj_dim = PD;
  span_out.embeds.resize((size_t)n_tokens * PD);
  memcpy(span_out.embeds.data(), b_span.cpu(), (size_t)n_tokens * PD * sizeof(float));
}

std::shared_ptr<const EncodedImageSpan> VisionEncoder::encode_image_bytes(const uint8_t* bytes, size_t len,
                                                                          std::string* err,
                                                                          bool* over_budget,
                                                                          uint64_t max_pixels_cap) const {
  int hdr_w = 0, hdr_h = 0;
  if (!inspect_image_header(bytes, len, hdr_w, hdr_h, err, over_budget)) return nullptr;
  const uint64_t eff_max_pixels =
      max_pixels_cap > 0 ? std::min(limits_.max_image_pixels, max_pixels_cap) : limits_.max_image_pixels;
  if ((uint64_t)hdr_w > eff_max_pixels / (uint64_t)hdr_h) {
    if (over_budget) *over_budget = true;
    if (err) {
      *err = "image dimensions (" + std::to_string(hdr_w) + "x" + std::to_string(hdr_h) +
             ") exceed remaining request pixel budget";
    }
    return nullptr;
  }

  uint64_t lo = 0, hi = 0;
  hash128_bytes(bytes, len, lo, hi);
  {
    std::lock_guard<std::mutex> lk(cache_mu_);
    for (size_t i = 0; i < cache_.size(); i++) {
      if (cache_[i].lo == lo && cache_[i].hi == hi && cache_[i].byte_len == len) {
        if (cache_[i].span->source_pixels > eff_max_pixels) {
          if (over_budget) *over_budget = true;
          if (err) *err = "cached image pixels exceed remaining request pixel budget";
          return nullptr;
        }
        auto hit = cache_[i];
        cache_.erase(cache_.begin() + (ptrdiff_t)i);
        cache_.push_back(hit);
        return hit.span;
      }
    }
  }
  Timer t;
  std::vector<float> patches;
  int n_vit_h = 0, n_vit_w = 0, n_llm_h = 0, n_llm_w = 0, orig_w = 0, orig_h = 0;
  if (!decode_to_patches(bytes, len, patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w, err, over_budget, &orig_w, &orig_h,
                         max_pixels_cap))
    return nullptr;
  auto sp = std::make_shared<EncodedImageSpan>();
  sp->hash_lo = lo;
  sp->hash_hi = hi;
  sp->orig_w = orig_w;
  sp->orig_h = orig_h;
  sp->source_pixels = (uint64_t)orig_w * (uint64_t)orig_h;
  encode_patches(patches.data(), n_vit_h, n_vit_w, n_llm_h, n_llm_w, *sp);
  fprintf(stderr, "serve: vision encoded %dx%d patches -> %d image tokens (%dx%d grid) in %.1f ms\n",
          n_vit_w, n_vit_h, sp->n_tokens, n_llm_w, n_llm_h, t.ms());
  {
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (cache_.size() >= 128) cache_.erase(cache_.begin());
    cache_.push_back(CacheEntry{lo, hi, len, sp});
  }
  return sp;
}

std::shared_ptr<const EncodedImageSpan> VisionEncoder::encode_json_block(const json::Value& block,
                                                                         bool allow_local_file,
                                                                         std::string* err,
                                                                         bool* over_budget,
                                                                         uint64_t* remaining_request_pixels) const {
  if (over_budget) *over_budget = false;
  const size_t max_b64_chars = (limits_.max_image_bytes / 3 + 2) * 4 + 4096;
  auto extract_url_or_b64 = [&](const std::string& url, bool is_raw_b64, std::vector<uint8_t>& out) -> bool {
    if (is_raw_b64) {
      if (url.size() > max_b64_chars) {
        if (over_budget) *over_budget = true;
        if (err) *err = "base64 image payload exceeds compressed size limit";
        return false;
      }
      if (!base64_decode(url, out)) {
        if (err) *err = "invalid base64 image data";
        return false;
      }
      return true;
    }
    if (url.rfind("data:", 0) == 0) {
      size_t comma = url.find(',');
      if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos) {
        if (err) *err = "unsupported data: image URL (expected ;base64,)";
        return false;
      }
      if (url.size() - (comma + 1) > max_b64_chars) {
        if (over_budget) *over_budget = true;
        if (err) *err = "data: image URL exceeds compressed size limit";
        return false;
      }
      if (!base64_decode(url.substr(comma + 1), out)) {
        if (err) *err = "invalid base64 payload in data: image URL";
        return false;
      }
      return true;
    }
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
      if (err) *err = "remote http(s) image URLs are disabled in local mode; send base64 data: URLs";
      return false;
    }
    if (!allow_local_file) {
      if (err) *err = "local file image paths are not allowed over HTTP; send base64 data: URLs";
      return false;
    }
    std::string path = url.rfind("file://", 0) == 0 ? url.substr(7) : url;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      if (err) *err = "cannot read image file: " + path;
      return false;
    }
    std::streamsize sz = in.tellg();
    if (sz <= 0) {
      if (err) *err = "empty image file: " + path;
      return false;
    }
    if ((uint64_t)sz > limits_.max_image_bytes) {
      if (over_budget) *over_budget = true;
      if (err) *err = "image file exceeds compressed size limit: " + path;
      return false;
    }
    in.seekg(0);
    out.resize((size_t)sz);
    if (!in.read((char*)out.data(), sz)) {
      if (err) *err = "failed reading image file: " + path;
      return false;
    }
    return true;
  };

  std::vector<uint8_t> raw;
  if (block["data"].is_string() && !block["data"].str().empty()) {
    if (!extract_url_or_b64(block["data"].str(), true, raw)) return nullptr;
  } else if (block["source"].is_object()) {
    const auto& src = block["source"];
    if (src["data"].is_string() && !src["data"].str().empty()) {
      if (!extract_url_or_b64(src["data"].str(), true, raw)) return nullptr;
    } else if (src["url"].is_string() && !src["url"].str().empty()) {
      if (!extract_url_or_b64(src["url"].str(), false, raw)) return nullptr;
    } else {
      if (err) *err = "image.source missing data or url";
      return nullptr;
    }
  } else if (block["image_url"].is_object() && block["image_url"]["url"].is_string()) {
    if (!extract_url_or_b64(block["image_url"]["url"].str(), false, raw)) return nullptr;
  } else if (block["image_url"].is_string()) {
    if (!extract_url_or_b64(block["image_url"].str(), false, raw)) return nullptr;
  } else if (block["url"].is_string() && !block["url"].str().empty()) {
    if (!extract_url_or_b64(block["url"].str(), false, raw)) return nullptr;
  } else {
    if (err) *err = "unrecognized image block format";
    return nullptr;
  }

  int hdr_w = 0, hdr_h = 0;
  if (!inspect_image_header(raw.data(), raw.size(), hdr_w, hdr_h, err, over_budget)) return nullptr;
  const uint64_t hdr_px = (uint64_t)hdr_w * (uint64_t)hdr_h;
  uint64_t px_cap = 0;
  if (remaining_request_pixels) {
    if (hdr_px > *remaining_request_pixels) {
      if (over_budget) *over_budget = true;
      if (err) {
        *err = "total decoded image pixels in request exceed vision budget (" +
               std::to_string(limits_.max_request_pixels) + " max pixels)";
      }
      return nullptr;
    }
    px_cap = *remaining_request_pixels;
  }
  auto sp = encode_image_bytes(raw.data(), raw.size(), err, over_budget, px_cap);
  if (!sp) return nullptr;
  if (remaining_request_pixels) {
    const uint64_t used = std::max(hdr_px, sp->source_pixels);
    *remaining_request_pixels = used >= *remaining_request_pixels ? 0 : (*remaining_request_pixels - used);
  }
  return sp;
}

}  // namespace ms::ds41
