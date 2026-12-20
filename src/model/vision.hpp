#pragma once
// Native Metal 4 DeepSeek-V4.1-Flash vision encoder (deepseek41v mmproj GGUF):
//   - Image decoding via Apple ImageIO/CoreGraphics + exact PIL-compatible bicubic letterbox pad (127,127,127)
//   - 32-layer 2D-RoPE bidirectional SigLIP2 ViT + 3x3 pixel-unshuffle Aligner on Metal 4 GPU (single command buffer,
//     resident BF16/F32 weight arena, online-softmax FlashAttention, MPP matmul2d tensor cores)
//   - Produces full image-span embeddings: [IMAGE_START] + ([IMAGE]*w + [IMAGE_NEW_LINE])*h + [IMAGE_END]
// Normative reference: deepseek-ai/DeepSeek-V4.1-Flash-1214 inference/{image_processor.py,vision.py,model.py}.
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/metal.hpp"
#include "tok/json.hpp"

namespace ms::ds41 {

inline constexpr int32_t kImageTokenId = 129264;  // <｜deepseek_image｜>

struct VisionLimits {
  int max_images_per_request = 16;             // max image blocks per request
  int max_image_edge = 16384;                  // max width or height of a single image (pixels)
  uint64_t max_image_pixels = 36000000ull;     // max decoded pixels per image (~36 MP; covers 8K 7680x4320)
  uint64_t max_request_pixels = 72000000ull;   // max cumulative decoded pixels across all images in one request
  size_t max_image_bytes = 32ull << 20;        // max compressed bytes per image (32 MiB)

  static VisionLimits from_env();
};

struct EncodedImageSpan {
  uint64_t hash_lo = 0;
  uint64_t hash_hi = 0;
  int orig_w = 0, orig_h = 0;
  uint64_t source_pixels = 0;
  int n_vit_h = 0, n_vit_w = 0;
  int n_llm_h = 0, n_llm_w = 0;
  int n_tokens = 0;              // n_llm_h * (n_llm_w + 1) + 2
  int proj_dim = 0;              // projector output width per token
  std::vector<float> embeds;     // [n_tokens * proj_dim] F32 (BF16-rounded to match reference h.dtype)
};

// Discover mmproj*.gguf alongside `model_path` (or from $MACSEEK_MMPROJ; "none"/"0"/"off" disables).
std::string find_mmproj_path(const std::string& model_path);

class VisionEncoder {
 public:
  VisionEncoder() = default;
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  static std::unique_ptr<VisionEncoder> load(const std::string& mmproj_path, std::string* err = nullptr,
                                             bool verbose = true);

  int proj_dim() const { return proj_dim_; }
  int patch_size() const { return patch_size_; }
  int downsample_ratio() const { return downsample_; }
  int min_pixels() const { return min_pixels_; }
  int max_image_tokens() const { return max_n_token_; }
  const std::string& path() const { return path_; }
  const VisionLimits& limits() const { return limits_; }
  void set_limits(const VisionLimits& lim) { limits_ = lim; }

  // Verify that this projector's output width matches the target language model's hidden size.
  bool validate_for_model_dim(int model_dim, std::string* err = nullptr) const;

  // Inspect compressed image header metadata (width, height) and enforce byte/dimension/pixel limits BEFORE decoding.
  bool inspect_image_header(const uint8_t* bytes, size_t len, int& width, int& height,
                            std::string* err = nullptr, bool* over_budget = nullptr) const;

  // Plan output token grid (n_llm_h, n_llm_w) and target pixel canvas (best_h, best_w) for an image of (width, height).
  void plan_grid(int width, int height, int& n_llm_h, int& n_llm_w, int& best_h, int& best_w) const;

  // Decode raw PNG/JPEG/WebP/GIF/HEIC/BMP bytes into ViT patches [n_vit_h * n_vit_w, 3 * p * p].
  bool decode_to_patches(const uint8_t* bytes, size_t len, std::vector<float>& patches, int& n_vit_h, int& n_vit_w,
                         int& n_llm_h, int& n_llm_w, std::string* err = nullptr, bool* over_budget = nullptr,
                         int* out_orig_w = nullptr, int* out_orig_h = nullptr,
                         uint64_t max_pixels_cap = 0) const;

  // Run Metal 4 GPU ViT + 3x3 Aligner on precomputed patches [n_vit_h * n_vit_w, 3 * p * p]:
  //   raw_aligner_out (optional): [n_llm_h * n_llm_w, proj_dim] unrounded F32 aligner output (for unit tests)
  //   span_out: full span with delimiters [n_tokens, proj_dim] BF16-rounded F32
  void encode_patches(const float* patches, int n_vit_h, int n_vit_w, int n_llm_h, int n_llm_w,
                      EncodedImageSpan& span_out, std::vector<float>* raw_aligner_out = nullptr) const;

  // Decode + encode an OpenAI/Anthropic/DeepSeek JSON image content block (`image_url` or `image`), with LRU caching.
  // When `allow_local_file` is false (HTTP server mode), only inline base64 / `data:` URLs are accepted.
  std::shared_ptr<const EncodedImageSpan> encode_json_block(const json::Value& block, bool allow_local_file,
                                                            std::string* err = nullptr,
                                                            bool* over_budget = nullptr,
                                                            uint64_t* remaining_request_pixels = nullptr) const;

  // Decode + encode raw compressed image bytes directly (with LRU caching).
  std::shared_ptr<const EncodedImageSpan> encode_image_bytes(const uint8_t* bytes, size_t len,
                                                             std::string* err = nullptr,
                                                             bool* over_budget = nullptr,
                                                             uint64_t max_pixels_cap = 0) const;

 private:
  struct BlockW {
    Buffer ln1_w;       // F32 [dim]
    Buffer qkv_w;       // BF16 [3*dim, dim]
    Buffer qkv_b;       // F32 [3*dim]
    Buffer out_w;       // BF16 [dim, dim]
    Buffer out_b;       // F32 [dim]
    Buffer ln2_w;       // F32 [dim]
    Buffer gate_up_w;   // BF16 [2*inter_dim, dim] (gate stacked over up for single GEMM)
    Buffer down_w;      // BF16 [dim, inter_dim]
  };

  std::string path_;
  int n_layers_ = 32;
  int dim_ = 1024;
  int n_heads_ = 16;
  int inter_dim_ = 2816;
  int patch_size_ = 14;
  int patch_cols_pad_ = 640;
  int proj_dim_ = 5120;
  int downsample_ = 3;
  int min_pixels_ = 295936;
  int max_n_token_ = 1024;
  float eps_ = 1e-6f;
  float rope_theta_ = 10000.0f;
  VisionLimits limits_;

  Buffer w_buf_;
  bool w_resident_ = false;
  Buffer patch_w_;      // F32 [dim, patch_cols_pad_]
  Buffer patch_b_;      // F32 [dim]
  std::vector<BlockW> blocks_;
  Buffer post_ln_w_;    // F32 [dim]
  Buffer mm1_w_;        // BF16 [proj_dim, dim * r * r]
  Buffer mm1_b_;        // F32 [proj_dim]
  Buffer mm2_w_;        // BF16 [proj_dim, proj_dim]
  Buffer mm2_b_;        // F32 [proj_dim]
  Buffer img_start_;    // F32 [proj_dim]
  Buffer img_end_;      // F32 [proj_dim]
  Buffer img_newline_;  // F32 [proj_dim]

  mutable std::mutex cache_mu_;
  mutable std::mutex exec_mu_;
  mutable Buffer ws_buf_;
  struct CacheEntry {
    uint64_t lo = 0, hi = 0;
    size_t byte_len = 0;
    std::shared_ptr<EncodedImageSpan> span;
  };
  mutable std::vector<CacheEntry> cache_;
};

// Validate `cand` against `model_dim` before attaching to `dst`; rejects incompatible projector widths cleanly.
bool attach_vision_projector(std::unique_ptr<VisionEncoder>& dst, std::unique_ptr<VisionEncoder> cand, int model_dim,
                             std::string* err = nullptr);

}  // namespace ms::ds41
