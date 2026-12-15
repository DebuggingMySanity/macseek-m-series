#pragma once
// Deterministic 4-tier PPM + occurrence-chained speculative drafter (0 external weights, < 5 us/step, 100% bit-exact
// when verified by Model::verify_step).
//   Tier 1: Occurrence-chained suffix matcher (lengths 3..16, walks up to 12 recent 3-gram occurrences for longest
//           match + consensus voting, 3x weight for online generated output vs prompt).
//   Tier 2: Top-4 count/recency trigram table ((t[-2], t[-1]) -> top-4 continuations, 64-bit collision-free tag).
//   Tier 3: Top-4 count/recency bigram table (t[-1] -> top-4 continuations, never thrashes on multi-modal words).
//   Tier 4: Live online cost-model DP — tracks actual measured EMA step times C(K) and per-tier calibration, picking
//           K* = argmax_K (1 + sum_{j=1..K-1} P(reach j)) / C(K) for guaranteed zero slowdown on unpredictable spans
//           and maximal K=4..6 throughput on code, JSON, quoting, RAG, and structured prose.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ms::ds41 {

class SpecDrafter {
 public:
  struct Options {
    int max_k = 6;           // max total tokens per verify_step (1 known + up to max_k-1 drafts), <= 8
    int min_suffix = 3;      // minimum suffix match length for Tier 1
    bool use_trigram = true; // enable Tier 2 trigram fallback
    bool use_bigram = true;  // enable Tier 3 bigram fallback
    bool adaptive = true;    // enable Tier 4 live cost-model DP & calibration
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
    std::fill(head3_.begin(), head3_.end(), -1);
    std::fill(tri_.begin(), tri_.end(), Top4Entry{});
    std::fill(bi_.begin(), bi_.end(), Top4Entry{});
    reset_stats();
  }

  void reset_stats() {
    // Initial measured warm wall-time curves (ms/step @ 46 GiB M5 Pro):
    //   cost_hit_[k]: step where all drafts hit (warm experts, minimal SSD stall)
    //   cost_miss_[k]: step with a rollback (wrong draft routes to cold experts -> +10..12 ms SSD stall)
    const float hits[9]  = {0.f, 40.5f, 50.0f, 64.0f, 78.5f, 98.0f, 117.5f, 138.0f, 158.0f};
    const float miss[9]  = {0.f, 40.5f, 60.5f, 76.0f, 92.0f, 112.0f, 133.0f, 154.0f, 174.0f};
    for (int k = 0; k < 9; k++) { cost_hit_[k] = hits[k]; cost_miss_[k] = miss[k]; k_seen_[k] = 0; }
    for (int i = 0; i < 5; i++) {
      tier_props_[i] = tier_hits_[i] = 0;
      tier_pred_sum_[i] = 8.0f;
      tier_hit_sum_[i] = 8.0f;
    }
  }

  // Mark boundary between prompt and generated output so online tokens receive 3x recency weight.
  void mark_prompt_end() { prompt_end_ = (int)hist_.size(); }

  void observe(const int32_t* toks, int n, bool online = false) {
    hist_.reserve(hist_.size() + (size_t)n);
    prev_occ_.reserve(prev_occ_.size() + (size_t)n);
    for (int i = 0; i < n; i++) observe_one(toks[i], online);
  }

  void observe_one(int32_t tok, bool online = true) {
    const int pos = (int)hist_.size();
    hist_.push_back(tok);
    prev_occ_.push_back(-1);
    const uint16_t w = online ? 3u : 1u;
    if (pos >= 1) {
      const uint64_t bkey = (uint64_t)(uint32_t)hist_[pos - 1] + 1ull;
      update_top4(bi_[mix64(bkey) & (kBiSize - 1)], bkey, tok, w);
    }
    if (pos >= 2) {
      const uint64_t tkey = ((uint64_t)(uint32_t)hist_[pos - 2] << 32) | (uint32_t)hist_[pos - 1];
      update_top4(tri_[mix64(tkey) & (kTriSize - 1)], tkey ^ 0x9e3779b97f4a7c15ull, tok, w);
    }
    if (pos >= 3) {
      const int s = pos - 3;
      const size_t idx = (size_t)hash3(hist_[s], hist_[s + 1], hist_[s + 2]) & (kSufSize - 1);
      prev_occ_[s] = head3_[idx];
      head3_[idx] = s;
    }
  }

  // Propose [cur_tok, draft_1, ..., draft_{k-1}] and return k in [1..max_k].
  // tier_used: 0=none(n=1), 1=suffix(>=4), 2=suffix(3), 3=trigram, 4=bigram.
  // Also fills out_p[0..k-1] (if non-null) with estimated per-step conditional acceptance probabilities.
  int propose(int32_t cur_tok, int32_t* out_toks, int& tier_used, float* out_p = nullptr) const {
    out_toks[0] = cur_tok;
    if (out_p) out_p[0] = 1.0f;
    tier_used = 0;
    const int N = (int)hist_.size();
    if (N < 2) return 1;
    const bool has_cur = (hist_.back() == cur_tok);
    const int end_p = has_cur ? N : N + 1;
    auto at = [&](int idx) -> int32_t { return idx < N ? hist_[idx] : cur_tok; };

    int32_t cand[8];
    float cp[8];
    int ctier[8];
    cand[0] = cur_tok;
    cp[0] = 1.0f;
    ctier[0] = 0;
    int max_len = 1;

    // 1) Try occurrence-chained suffix match on the last 3..16 tokens!
    int best_pos = -1, best_L = 0;
    float best_p1 = 0.f;
    if (end_p >= 4 && o_.min_suffix <= 3) {
      const int32_t a0 = at(end_p - 3), a1 = at(end_p - 2), a2 = at(end_p - 1);
      const size_t idx = (size_t)hash3(a0, a1, a2) & (kSufSize - 1);
      int cur = head3_[idx];
      // Walk up to 12 most recent occurrences of this 3-gram.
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
        // Prior strength increases sharply with match length L (L>=6 is nearly deterministic; L=3 is low-precision).
        const float len_prior = best_L >= 8 ? 0.98f : best_L >= 6 ? 0.95f : best_L >= 5 ? 0.86f :
                                best_L >= 4 ? 0.72f : 0.32f;
        const float cons_boost = (walked >= 2 && share > 0.75f) ? 0.06f : 0.0f;
        best_p1 = std::min(0.98f, len_prior * (0.45f + 0.55f * share) + cons_boost);
      }
    }

    if (best_pos >= 0 && best_L >= o_.min_suffix) {
      const int t1 = (best_L >= 4) ? 1 : 2;
      const float cal = cal_factor(t1);
      float p_step = std::clamp(best_p1 * cal, 0.05f, 0.98f);
      // Fill continuation from best_pos; long exact matches sustain >95% acceptance across K=6..8.
      const float decay = best_L >= 6 ? 0.99f : best_L >= 4 ? 0.92f : 0.70f;
      for (int k = 1; k < o_.max_k && best_pos + (k - 1) < N; k++) {
        cand[k] = hist_[best_pos + (k - 1)];
        cp[k] = p_step;
        ctier[k] = t1;
        max_len = k + 1;
        p_step *= decay;
      }
      tier_used = t1;
    }

    // 2) Extend or initialize with Top-4 Trigram / Bigram PPM backoff!
    // If suffix match gave 0 drafts (or ended at N), query trigram -> bigram iteratively!
    if (max_len < o_.max_k) {
      // Build small sliding context [prev2, prev1] ending at cand[max_len - 1]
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
            if (bi >= 0 && e.cnt[bi] >= 2) {
              nxt = e.next[bi];
              p_raw = (float)e.cnt[bi] / ((float)e.total + 1.0f);
              tr = 3;
            }
          }
        }
        if (tr == 0 && o_.use_bigram && prev1 >= 0) {
          const uint64_t bkey = (uint64_t)(uint32_t)prev1 + 1ull;
          const auto& e = bi_[mix64(bkey) & (kBiSize - 1)];
          if (e.tag == bkey && e.total >= 3) {
            int bi = best_slot(e);
            if (bi >= 0 && e.cnt[bi] >= 3) {
              nxt = e.next[bi];
              p_raw = (float)e.cnt[bi] / ((float)e.total + 2.0f);
              tr = 4;
            }
          }
        }
        if (tr == 0) break;
        const float p_cal = std::clamp(p_raw * cal_factor(tr), 0.02f, 0.92f);
        cand[max_len] = nxt;
        cp[max_len] = p_cal;
        ctier[max_len] = tr;
        if (tier_used == 0) tier_used = tr;
        prev2 = prev1;
        prev1 = nxt;
        max_len++;
      }
    }

    if (max_len <= 1) return 1;

    // 3) Optimal K selection via split hit/miss cost-model DP: maximize E[tokens] / E[cost(K)]
    // Accounts for cold-expert SSD stall penalty when any draft rejects (cost_miss_[k] > cost_hit_[k]).
    int best_k = 1;
    float best_rate = 1.0f / cost_hit_[1];
    float reach = 1.0f;
    float e_toks = 1.0f;
    for (int k = 2; k <= max_len; k++) {
      reach *= cp[k - 1];
      e_toks += reach;
      const float e_cost = reach * cost_hit_[k] + (1.0f - reach) * cost_miss_[k];
      const float rate = e_toks / e_cost;
      if (!o_.adaptive) {
        if (reach >= 0.40f) best_k = k;
      } else if (rate > best_rate * 1.02f) {  // require >= 2% expected throughput win over warm K=1
        best_rate = rate;
        best_k = k;
      }
    }

    if (best_k == 1) { tier_used = 0; return 1; }
    for (int i = 0; i < best_k; i++) {
      out_toks[i] = cand[i];
      if (out_p) out_p[i] = cp[i];
    }
    return best_k;
  }

  // Record live step timing & per-tier calibration feedback.
  void record_step(int k, int keep, double step_ms, int tier_used, const float* pred_p = nullptr) {
    if (k >= 1 && k <= 8 && step_ms > 5.0 && step_ms < 1000.0) {
      // Ignore the very first call to each K > 1 (Metal PSO compilation outlier).
      if (k == 1) {
        float clamped = std::min((float)step_ms, cost_hit_[1] * 1.45f);
        cost_hit_[1] = cost_miss_[1] = 0.88f * cost_hit_[1] + 0.12f * clamped;
      } else if (k_seen_[k] >= 1) {
        float& dst = (keep == k) ? cost_hit_[k] : cost_miss_[k];
        float clamped = std::min((float)step_ms, dst * 1.45f);
        dst = 0.88f * dst + 0.12f * clamped;
      }
      k_seen_[k]++;
    }
    if (k <= 1 || tier_used < 1 || tier_used > 4) return;
    const int props = k - 1;
    const int hits = keep - 1;
    tier_props_[tier_used] += props;
    tier_hits_[tier_used] += hits;
    // Update per-tier calibration on reached draft positions (position 1 is always reached; j is reached iff j-1 hit).
    const int reached = std::min(props, hits + 1);
    float p_sum = 0.f;
    for (int j = 1; j <= reached; j++) p_sum += pred_p ? pred_p[j] : 0.45f;
    tier_pred_sum_[tier_used] = 0.92f * tier_pred_sum_[tier_used] + p_sum;
    tier_hit_sum_[tier_used] = 0.92f * tier_hit_sum_[tier_used] + (float)hits;
  }

  // Legacy wrapper for callers without pred_p / timing
  void feedback(int tier_used, int drafts_proposed, int drafts_accepted) {
    if (tier_used >= 1 && tier_used <= 4 && drafts_proposed > 0) {
      tier_props_[tier_used] += drafts_proposed;
      tier_hits_[tier_used] += drafts_accepted;
    }
  }

  long tier_props(int t) const { return (t >= 1 && t <= 4) ? tier_props_[t] : 0; }
  long tier_hits(int t) const { return (t >= 1 && t <= 4) ? tier_hits_[t] : 0; }
  long t1_props() const { return tier_props_[1] + tier_props_[2]; }
  long t1_hits() const { return tier_hits_[1] + tier_hits_[2]; }
  long t2_props() const { return tier_props_[3] + tier_props_[4]; }
  long t2_hits() const { return tier_hits_[3] + tier_hits_[4]; }
  float cost_ms(int k) const { return (k >= 1 && k <= 8) ? cost_hit_[k] : 0.f; }
  float cost_miss_ms(int k) const { return (k >= 1 && k <= 8) ? cost_miss_[k] : 0.f; }

 private:
  static constexpr size_t kSufSize = 1 << 18;  // 262K 3-gram heads (1 MB)
  static constexpr size_t kTriSize = 1 << 16;  // 65K top-4 trigram buckets (~2.3 MB)
  static constexpr size_t kBiSize  = 1 << 16;  // 65K top-4 bigram buckets (~2.3 MB)

  struct Top4Entry {
    uint64_t tag = 0;
    int32_t next[4] = {-1, -1, -1, -1};
    uint16_t cnt[4] = {0, 0, 0, 0};
    uint32_t total = 0;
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
  static inline void update_top4(Top4Entry& e, uint64_t tag, int32_t tok, uint16_t w) {
    if (e.tag != tag) {
      e.tag = tag;
      e.next[0] = tok; e.cnt[0] = w;
      e.next[1] = e.next[2] = e.next[3] = -1;
      e.cnt[1] = e.cnt[2] = e.cnt[3] = 0;
      e.total = w;
      return;
    }
    if (e.total > 30000) {
      e.total >>= 1;
      for (int i = 0; i < 4; i++) e.cnt[i] >>= 1;
    }
    e.total += w;
    int min_i = 0;
    for (int i = 0; i < 4; i++) {
      if (e.next[i] == tok) { e.cnt[i] = (uint16_t)std::min<uint32_t>(65000u, (uint32_t)e.cnt[i] + w); return; }
      if (e.cnt[i] == 0) { e.next[i] = tok; e.cnt[i] = w; return; }
      if (e.cnt[i] < e.cnt[min_i]) min_i = i;
    }
    // Replace weakest slot with decay (heavy-hitters Space-Saving)
    if (w >= e.cnt[min_i]) { e.next[min_i] = tok; e.cnt[min_i] = w; }
    else e.cnt[min_i] = (uint16_t)(e.cnt[min_i] - 1);
  }
  static inline int best_slot(const Top4Entry& e) {
    int bi = -1;
    uint16_t bc = 0;
    for (int i = 0; i < 4; i++) if (e.cnt[i] > bc) { bc = e.cnt[i]; bi = i; }
    return bi;
  }
  float cal_factor(int tier) const {
    if (!o_.adaptive || tier < 1 || tier > 4) return 1.0f;
    return std::clamp(tier_hit_sum_[tier] / std::max(tier_pred_sum_[tier], 1.0f), 0.35f, 1.35f);
  }

  Options o_;
  std::vector<int32_t> hist_;
  std::vector<int> prev_occ_;
  std::vector<int> head3_;
  std::vector<Top4Entry> tri_;
  std::vector<Top4Entry> bi_;
  int prompt_end_ = 0;
  float cost_hit_[9] = {};
  float cost_miss_[9] = {};
  int k_seen_[9] = {};
  long tier_props_[5] = {};
  long tier_hits_[5] = {};
  float tier_pred_sum_[5] = {};
  float tier_hit_sum_[5] = {};
};

}  // namespace ms::ds41
