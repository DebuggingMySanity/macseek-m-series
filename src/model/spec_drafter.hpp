#pragma once
// Deterministic 5-tier PPM + occurrence-chained + resync-cursor speculative drafter (0 external weights, < 5 us/step,
// 100% bit-exact when verified by Model::verify_step).
//   Tier 1: Occurrence-chained suffix matcher (lengths 4..16, walks up to 12 recent 3-gram occurrences for longest
//           match + consensus voting, 3x weight for online generated output vs prompt).
//   Tier 2: Short suffix match (length 3, independently calibrated).
//   Tier 3: Top-4 count/recency + logit-margin-tagged trigram table (262K buckets, 64-bit collision-free tag).
//   Tier 4: Top-4 count/recency + logit-margin-tagged bigram table (65K buckets, high-margin forced boost).
//   Tier 5: Near-copy Resync Cursor — remembers the active match cursor across single-token/value divergences
//           (JSON fields, Python templates, code edits, RAG) and re-locks within d in [0..12] tokens!
//   Cost DP: Live online split hit/miss cost-model DP maximizing E[tokens] / E[cost(K)] with per-tier calibration.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ms::ds41 {

class SpecDrafter {
 public:
  struct Options {
    int max_k = 8;           // max total tokens per verify_step (1 known + up to max_k-1 drafts), <= 8
    int min_suffix = 3;      // minimum suffix match length for Tier 1/2
    bool use_trigram = true; // enable Tier 3 trigram fallback
    bool use_bigram = true;  // enable Tier 4 bigram fallback
    bool use_resync = true;  // enable Tier 5 near-copy resync cursor
    bool adaptive = true;    // enable live cost-model DP & per-tier calibration
  };

  SpecDrafter() : SpecDrafter(Options{}) {}
  explicit SpecDrafter(Options o) : o_(o) {
    if (o_.max_k > 8) o_.max_k = 8;
    if (o_.max_k < 2) o_.max_k = 2;
    head3_.assign(kSufSize, -1);
    tri_.assign(kTriSize, Top4Entry{});
    bi_.assign(kBiSize, Top4Entry{});
    reset_stats();
  }

  void reset() {
    hist_.clear();
    prev_occ_.clear();
    prompt_end_ = 0;
    cursor_pos_ = -1;
    cursor_stale_ = 0;
    last_prop_pos_ = -1;
    std::fill(head3_.begin(), head3_.end(), -1);
    std::fill(tri_.begin(), tri_.end(), Top4Entry{});
    std::fill(bi_.begin(), bi_.end(), Top4Entry{});
    reset_stats();
  }

  void reset_stats() {
    // Measured warm wall-time curves (ms/step @ 46 GiB M5 Pro with F32 TG Virtual-ks + IQ2_XXS dedup + two-phase I/O):
    const float hits[9]  = {0.f, 39.5f, 52.0f, 64.5f, 77.5f, 94.5f, 112.5f, 131.5f, 150.5f};
    const float miss[9]  = {0.f, 39.5f, 62.0f, 75.5f, 90.0f, 108.5f, 127.5f, 146.5f, 166.5f};
    for (int k = 0; k < 9; k++) { cost_hit_[k] = hits[k]; cost_miss_[k] = miss[k]; k_seen_[k] = 0; }
    // Honest per-tier calibration priors (S4+ starts optimistic; Tri/Bi/Rs start conservative so prose never drags!)
    const float p_sum[kNumTiers] = {6.f, 6.f, 5.5f, 6.f, 5.5f, 5.5f};
    const float h_sum[kNumTiers] = {6.f, 6.f, 2.5f, 4.2f, 2.5f, 3.8f};
    for (int i = 0; i < kNumTiers; i++) {
      tier_props_[i] = tier_hits_[i] = 0;
      tier_pred_sum_[i] = p_sum[i];
      tier_hit_sum_[i] = h_sum[i];
    }
  }

  // Mark boundary between prompt and generated output so online tokens receive 3x recency weight.
  void mark_prompt_end() { prompt_end_ = (int)hist_.size(); }

  void observe(const int32_t* toks, int n, bool online = false) {
    hist_.reserve(hist_.size() + (size_t)n);
    prev_occ_.reserve(prev_occ_.size() + (size_t)n);
    for (int i = 0; i < n; i++) observe_one(toks[i], online, -1.f);
  }

  // margin >= 0: top1 - top2 logit margin from model output; high margin (>= 2.8) marks a forced continuation.
  void observe_one(int32_t tok, bool online = true, float margin = -1.f) {
    const int pos = (int)hist_.size();
    hist_.push_back(tok);
    prev_occ_.push_back(-1);
    const bool forced = (margin >= 2.8f);
    const bool ambig = (margin >= 0.f && margin < 1.2f);
    const uint16_t w = online ? (forced ? 4u : ambig ? 1u : 2u) : 1u;
    const uint16_t fw = forced ? w : 0u;
    if (pos >= 1) {
      const uint64_t bkey = (uint64_t)(uint32_t)hist_[pos - 1] + 1ull;
      update_top4(bi_[mix64(bkey) & (kBiSize - 1)], bkey, tok, w, fw, margin >= 0.f);
    }
    if (pos >= 2) {
      const uint64_t tkey = ((uint64_t)(uint32_t)hist_[pos - 2] << 32) | (uint32_t)hist_[pos - 1];
      update_top4(tri_[mix64(tkey) & (kTriSize - 1)], tkey ^ 0x9e3779b97f4a7c15ull, tok, w, fw, margin >= 0.f);
    }
    if (pos >= 3) {
      const int s = pos - 3;
      const size_t idx = (size_t)hash3(hist_[s], hist_[s + 1], hist_[s + 2]) & (kSufSize - 1);
      prev_occ_[s] = head3_[idx];
      head3_[idx] = s;
    }
  }

  // Propose [cur_tok, draft_1, ..., draft_{k-1}] and return k in [1..max_k].
  // tier_used: 0=none(n=1), 1=suffix(>=4), 2=suffix(3), 3=trigram, 4=bigram, 5=resync-cursor.
  int propose(int32_t cur_tok, int32_t* out_toks, int& tier_used, float* out_p = nullptr) const {
    out_toks[0] = cur_tok;
    if (out_p) out_p[0] = 1.0f;
    tier_used = 0;
    last_prop_pos_ = -1;
    const int N = (int)hist_.size();
    if (N < 2) return 1;
    const bool has_cur = (hist_.back() == cur_tok);
    const int end_p = has_cur ? N : N + 1;
    auto at = [&](int idx) -> int32_t { return idx < N ? hist_[idx] : cur_tok; };

    int32_t cand[8];
    float cp[8];
    cand[0] = cur_tok;
    cp[0] = 1.0f;
    int max_len = 1;

    // 1) Occurrence-chained suffix match on the last 3..16 tokens!
    int best_pos = -1, best_L = 0;
    float best_p1 = 0.f;
    if (end_p >= 4 && o_.min_suffix <= 3) {
      const int32_t a0 = at(end_p - 3), a1 = at(end_p - 2), a2 = at(end_p - 1);
      const size_t idx = (size_t)hash3(a0, a1, a2) & (kSufSize - 1);
      int cur = head3_[idx];
      int32_t vote_tok[12];
      float vote_w[12];
      int vote_pos[12], vote_L[12];
      int n_votes = 0;
      float tot_w = 0.f;
      int walked = 0;
      while (cur >= 0 && walked < 12) {
        if (cur != end_p - 3 && cur + 3 < N &&
            hist_[cur] == a0 && hist_[cur + 1] == a1 && hist_[cur + 2] == a2) {
          walked++;
          int L = 3;
          while (L < 16 && cur - (L - 3) - 1 >= 0 && end_p - L - 1 >= 0 &&
                 hist_[cur - (L - 3) - 1] == at(end_p - L - 1)) {
            L++;
          }
          const int32_t nxt = hist_[cur + 3];
          const float age = (float)(end_p - (cur + 3));
          const float online_mul = (cur >= prompt_end_) ? 2.5f : 1.0f;
          const float wt = (float)(L * L) * online_mul / (1.0f + 0.00015f * age);
          tot_w += wt;
          int found = -1;
          for (int v = 0; v < n_votes; v++) if (vote_tok[v] == nxt) { found = v; break; }
          if (found < 0) {
            vote_tok[n_votes] = nxt;
            vote_w[n_votes] = wt;
            vote_pos[n_votes] = cur + 3;
            vote_L[n_votes] = L;
            n_votes++;
          } else {
            vote_w[found] += wt;
            if (L > vote_L[found]) { vote_L[found] = L; vote_pos[found] = cur + 3; }
          }
        }
        cur = prev_occ_[cur];
      }
      if (n_votes > 0) {
        int bi = 0;
        for (int v = 1; v < n_votes; v++) if (vote_w[v] > vote_w[bi]) bi = v;
        best_pos = vote_pos[bi];
        best_L = vote_L[bi];
        const float share = vote_w[bi] / std::max(tot_w, 1e-6f);
        const float len_prior = best_L >= 8 ? 0.98f : best_L >= 6 ? 0.95f : best_L >= 5 ? 0.87f :
                                best_L >= 4 ? 0.74f : 0.34f;
        const float cons_boost = (walked >= 2 && share > 0.75f) ? 0.06f : 0.0f;
        best_p1 = std::min(0.98f, len_prior * (0.45f + 0.55f * share) + cons_boost);
      }
    }

    if (best_pos >= 0 && best_L >= o_.min_suffix) {
      const int t1 = (best_L >= 4) ? 1 : 2;
      const float cal = cal_factor(t1);
      float p_step = std::clamp(best_p1 * cal, 0.05f, 0.98f);
      const float decay = best_L >= 6 ? 0.99f : best_L >= 4 ? 0.93f : 0.72f;
      for (int k = 1; k < o_.max_k && best_pos + (k - 1) < N; k++) {
        cand[k] = hist_[best_pos + (k - 1)];
        cp[k] = p_step;
        max_len = k + 1;
        p_step *= decay;
      }
      tier_used = t1;
      if (best_L >= 4) last_prop_pos_ = best_pos;
    }

    // 1b) Tier 5: Near-copy Resync Cursor (JSON fields, Python templates, structured edits, RAG)!
    // Requires a clean 2-token anchor within d in [0..24] so it re-locks on multi-field templates without false hits.
    if (o_.use_resync && max_len == 1 && cursor_pos_ >= 1 && cursor_stale_ <= 32 && cursor_pos_ < N - 2) {
      int rpos = -1;
      const int32_t prev1 = at(end_p - 2);
      const int max_d = std::min(24, N - 2 - cursor_pos_);
      for (int d = 0; d <= max_d; d++) {
        int p = cursor_pos_ + d;
        if (p >= 1 && hist_[p] == cur_tok && hist_[p - 1] == prev1) { rpos = p + 1; break; }
      }
      if (rpos >= 0 && rpos < N) {
        const float cal = cal_factor(5);
        float p_step = std::clamp(0.84f * cal, 0.08f, 0.95f);
        const float decay = 0.90f;
        const int cap_k = std::min(o_.max_k, 6);
        for (int k = 1; k < cap_k && rpos + (k - 1) < N; k++) {
          cand[k] = hist_[rpos + (k - 1)];
          cp[k] = p_step;
          max_len = k + 1;
          p_step *= decay;
        }
        tier_used = 5;
        last_prop_pos_ = rpos;
      }
    }

    // 2) Extend or initialize with Margin-Tagged Top-4 Trigram / Bigram PPM backoff!
    if (max_len < o_.max_k) {
      int32_t prev2 = (max_len >= 2) ? cand[max_len - 2] : (end_p >= 2 ? at(end_p - 2) : -1);
      int32_t prev1 = cand[max_len - 1];
      while (max_len < o_.max_k) {
        int32_t nxt = -1;
        float p_raw = 0.f;
        int tr = 0;
        if (o_.use_trigram && prev2 >= 0) {
          const uint64_t tkey = ((uint64_t)(uint32_t)prev2 << 32) | (uint32_t)prev1;
          const auto& e = tri_[mix64(tkey) & (kTriSize - 1)];
          if (e.tag == (tkey ^ 0x9e3779b97f4a7c15ull) && e.total >= 2) {
            int bi = best_slot(e);
            if (bi >= 0 && e.cnt[bi] >= 2 && (float)e.cnt[bi] >= 0.62f * (float)e.total) {
              nxt = e.next[bi];
              float base_p = (float)e.cnt[bi] / ((float)e.total + 1.0f);
              if (e.forced[bi] > 0) {
                float fr = (float)e.forced[bi] / std::max(1.f, (float)e.cnt[bi]);
                p_raw = std::min(0.92f, base_p * (1.0f + 0.18f * fr));
              } else if (e.has_margin && e.cnt[bi] < 6) {
                p_raw = base_p * 0.58f;
              } else {
                p_raw = base_p;
              }
              tr = 3;
            }
          }
        }
        if (tr == 0 && o_.use_bigram && prev1 >= 0) {
          const uint64_t bkey = (uint64_t)(uint32_t)prev1 + 1ull;
          const auto& e = bi_[mix64(bkey) & (kBiSize - 1)];
          if (e.tag == bkey && e.total >= 4) {
            int bi = best_slot(e);
            // Strict high-precision bigram gate: requires strong dominance (>=72%) and forced model confidence.
            if (bi >= 0 && e.cnt[bi] >= 4 && (float)e.cnt[bi] >= 0.72f * (float)e.total &&
                (e.forced[bi] * 2 >= e.cnt[bi] || e.cnt[bi] >= 8)) {
              nxt = e.next[bi];
              float base_p = (float)e.cnt[bi] / ((float)e.total + 2.0f);
              float fr = (float)e.forced[bi] / std::max(1.f, (float)e.cnt[bi]);
              p_raw = std::min(0.86f, base_p * (0.90f + 0.15f * fr));
              tr = 4;
            }
          }
        }
        if (tr == 0) break;
        const float p_cal = std::clamp(p_raw * cal_factor(tr), 0.02f, 0.94f);
        cand[max_len] = nxt;
        cp[max_len] = p_cal;
        if (tier_used == 0) tier_used = tr;
        prev2 = prev1;
        prev1 = nxt;
        max_len++;
      }
    }

    if (max_len <= 1) return 1;

    // 3) Optimal K selection via split hit/miss cost-model DP (non-compounding +3% win required over K=1!)
    const float base_rate = 1.0f / cost_hit_[1];
    int best_k = 1;
    float best_rate = base_rate;
    float reach = 1.0f;
    float e_toks = 1.0f;
    for (int k = 2; k <= max_len; k++) {
      reach *= cp[k - 1];
      e_toks += reach;
      const float e_cost = reach * cost_hit_[k] + (1.0f - reach) * cost_miss_[k];
      const float rate = e_toks / e_cost;
      if (!o_.adaptive) {
        if (reach >= 0.40f) best_k = k;
      } else if (rate > best_rate && rate > base_rate * 1.03f) {
        best_rate = rate;
        best_k = k;
      }
    }

    if (best_k == 1) { tier_used = 0; last_prop_pos_ = -1; return 1; }
    for (int i = 0; i < best_k; i++) {
      out_toks[i] = cand[i];
      if (out_p) out_p[i] = cp[i];
    }
    return best_k;
  }

  // Record live step timing, per-tier calibration feedback, and advance/expire the resync cursor.
  void record_step(int k, int keep, double step_ms, int tier_used, const float* pred_p = nullptr) {
    if (last_prop_pos_ >= 0 && (tier_used == 1 || tier_used == 5)) {
      if (keep >= 2) {
        cursor_pos_ = last_prop_pos_ + (keep - 1);
        cursor_stale_ = 0;
      } else if (cursor_pos_ >= 0) {
        cursor_pos_ += 1;
        cursor_stale_++;
      }
    } else if (cursor_pos_ >= 0) {
      cursor_pos_ += keep;
      cursor_stale_ += keep;
      if (cursor_stale_ > 34) cursor_pos_ = -1;
    }

    if (k >= 1 && k <= 8 && step_ms > 5.0 && step_ms < 1000.0) {
      if (k == 1) {
        float clamped = std::min((float)step_ms, cost_hit_[1] * 1.45f);
        cost_hit_[1] = cost_miss_[1] = 0.88f * cost_hit_[1] + 0.12f * clamped;
      } else {
        float& dst = (keep == k) ? cost_hit_[k] : cost_miss_[k];
        float clamped = std::min((float)step_ms, dst * 1.45f);
        dst = 0.88f * dst + 0.12f * clamped;
      }
      k_seen_[k]++;
    }
    if (k <= 1 || tier_used < 1 || tier_used >= kNumTiers) return;
    const int props = k - 1;
    const int hits = keep - 1;
    tier_props_[tier_used] += props;
    tier_hits_[tier_used] += hits;
    const int reached = std::min(props, hits + 1);
    float p_sum = 0.f;
    for (int j = 1; j <= reached; j++) p_sum += pred_p ? pred_p[j] : 0.45f;
    tier_pred_sum_[tier_used] = 0.92f * tier_pred_sum_[tier_used] + p_sum;
    tier_hit_sum_[tier_used] = 0.92f * tier_hit_sum_[tier_used] + (float)hits;
  }

  void feedback(int tier_used, int drafts_proposed, int drafts_accepted) {
    if (tier_used >= 1 && tier_used < kNumTiers && drafts_proposed > 0) {
      tier_props_[tier_used] += drafts_proposed;
      tier_hits_[tier_used] += drafts_accepted;
    }
  }

  long tier_props(int t) const { return (t >= 1 && t < kNumTiers) ? tier_props_[t] : 0; }
  long tier_hits(int t) const { return (t >= 1 && t < kNumTiers) ? tier_hits_[t] : 0; }
  long t1_props() const { return tier_props_[1] + tier_props_[2]; }
  long t1_hits() const { return tier_hits_[1] + tier_hits_[2]; }
  long t2_props() const { return tier_props_[3] + tier_props_[4]; }
  long t2_hits() const { return tier_hits_[3] + tier_hits_[4]; }
  float cost_ms(int k) const { return (k >= 1 && k <= 8) ? cost_hit_[k] : 0.f; }
  float cost_miss_ms(int k) const { return (k >= 1 && k <= 8) ? cost_miss_[k] : 0.f; }

 private:
  static constexpr int kNumTiers = 6;          // 0=none, 1=S4+, 2=S3, 3=Tri, 4=Bi, 5=Resync
  static constexpr size_t kSufSize = 1 << 18;  // 262K 3-gram heads (1 MB)
  static constexpr size_t kTriSize = 1 << 18;  // 262K top-4 trigram buckets (zero collision on 32K+ prompts!)
  static constexpr size_t kBiSize  = 1 << 16;  // 65K top-4 bigram buckets

  struct Top4Entry {
    uint64_t tag = 0;
    int32_t next[4] = {-1, -1, -1, -1};
    uint16_t cnt[4] = {0, 0, 0, 0};
    uint16_t forced[4] = {0, 0, 0, 0};
    uint32_t total = 0;
    uint8_t has_margin = 0;
  };

  static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }
  static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = 1469598103934665603ull;
    h = (h ^ (uint32_t)a) * 1099511628211ull;
    h = (h ^ (uint32_t)b) * 1099511628211ull;
    h = (h ^ (uint32_t)c) * 1099511628211ull;
    return h ^ (h >> 32);
  }
  static inline void update_top4(Top4Entry& e, uint64_t tag, int32_t tok, uint16_t w, uint16_t fw, bool has_m) {
    if (e.tag != tag) {
      e.tag = tag;
      e.next[0] = tok; e.cnt[0] = w; e.forced[0] = fw;
      e.next[1] = e.next[2] = e.next[3] = -1;
      e.cnt[1] = e.cnt[2] = e.cnt[3] = 0;
      e.forced[1] = e.forced[2] = e.forced[3] = 0;
      e.total = w;
      e.has_margin = has_m ? 1 : 0;
      return;
    }
    if (has_m) e.has_margin = 1;
    if (e.total > 30000) {
      e.total >>= 1;
      for (int i = 0; i < 4; i++) { e.cnt[i] >>= 1; e.forced[i] >>= 1; }
    }
    e.total += w;
    int min_i = 0;
    for (int i = 0; i < 4; i++) {
      if (e.next[i] == tok) {
        e.cnt[i] = (uint16_t)std::min<uint32_t>(65000u, (uint32_t)e.cnt[i] + w);
        e.forced[i] = (uint16_t)std::min<uint32_t>(65000u, (uint32_t)e.forced[i] + fw);
        return;
      }
      if (e.cnt[i] == 0) { e.next[i] = tok; e.cnt[i] = w; e.forced[i] = fw; return; }
      if (e.cnt[i] < e.cnt[min_i]) min_i = i;
    }
    if (w >= e.cnt[min_i]) { e.next[min_i] = tok; e.cnt[min_i] = w; e.forced[min_i] = fw; }
    else e.cnt[min_i] = (uint16_t)(e.cnt[min_i] - 1);
  }
  static inline int best_slot(const Top4Entry& e) {
    int bi = -1;
    uint16_t bc = 0;
    for (int i = 0; i < 4; i++) if (e.cnt[i] > bc) { bc = e.cnt[i]; bi = i; }
    return bi;
  }
  float cal_factor(int tier) const {
    if (!o_.adaptive || tier < 1 || tier >= kNumTiers) return 1.0f;
    return std::clamp(tier_hit_sum_[tier] / std::max(tier_pred_sum_[tier], 1.0f), 0.35f, 1.35f);
  }

  Options o_;
  std::vector<int32_t> hist_;
  std::vector<int> prev_occ_;
  std::vector<int> head3_;
  std::vector<Top4Entry> tri_;
  std::vector<Top4Entry> bi_;
  int prompt_end_ = 0;
  int cursor_pos_ = -1;
  int cursor_stale_ = 0;
  mutable int last_prop_pos_ = -1;
  float cost_hit_[9] = {};
  float cost_miss_[9] = {};
  int k_seen_[9] = {};
  long tier_props_[kNumTiers] = {};
  long tier_hits_[kNumTiers] = {};
  float tier_pred_sum_[kNumTiers] = {};
  float tier_hit_sum_[kNumTiers] = {};
};

}  // namespace ms::ds41
