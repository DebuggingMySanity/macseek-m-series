#include "store/io_pool.hpp"

#include "gguf/gguf.hpp"

#include <pthread.h>
#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>

namespace ms {

IoPool::IoPool(int threads, size_t scratch_bytes) : scratch_(scratch_bytes) {
  if (threads < 1) threads = 1;
  for (int i = 0; i < threads; i++) workers_.emplace_back([this, i] { run(i); });
}

IoPool::~IoPool() {
  { std::lock_guard<std::mutex> g(mu_); stop_ = true; }
  cv_.notify_all();
  for (auto& t : workers_) t.join();
}

void IoPool::submit(IoRequestPtr r) {
  r->remaining.store(r->chunks.size());
  size_t gu_cnt = 0;
  for (const auto& c : r->chunks) if (c.tag == 0) gu_cnt++;
  r->gu_remaining.store(gu_cnt);
  if (r->chunks.empty()) { if (r->on_gu_done) r->on_gu_done(); if (r->on_done) r->on_done(*r); return; }
  int p = r->priority ? 1 : 0;
  size_t n = r->chunks.size();
  {
    std::lock_guard<std::mutex> g(mu_);
    r->next = 0; r->queued = true;
    q_[p].push_back(std::move(r));
  }
  (void)n;
  cv_.notify_one();
}

void IoPool::submit(std::vector<IoRequestPtr>& rs) {
  size_t chunks = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    for (auto& r : rs) {
      r->remaining.store(r->chunks.size());
      size_t gu_cnt = 0;
      for (const auto& c : r->chunks) if (c.tag == 0) gu_cnt++;
      r->gu_remaining.store(gu_cnt);
      r->next = 0; r->queued = true;
      chunks += r->chunks.size();
      q_[r->priority ? 1 : 0].push_back(r);
    }
  }
  if (chunks > 1) cv_.notify_all();
  else if (chunks == 1) cv_.notify_one();
  rs.clear();
}

size_t IoPool::queued_prefetch_requests() const {
  std::lock_guard<std::mutex> g(mu_);
  return q_[1].size();
}

void IoPool::promote(IoRequest* r) {
  std::lock_guard<std::mutex> g(mu_);
  if (!r->queued || r->priority == 0) return;
  for (auto it = q_[1].begin(); it != q_[1].end(); ++it)
    if (it->get() == r) { IoRequestPtr p = *it; q_[1].erase(it); p->priority = 0; q_[0].push_back(std::move(p)); return; }
}

void IoPool::cancel(IoRequest* r) {
  if (!r) return;
  r->cancelled.store(true, std::memory_order_release);
  IoRequestPtr done_req;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (r->queued && r->priority == 1) {
      for (auto it = q_[1].begin(); it != q_[1].end(); ++it) {
        if (it->get() == r) {
          IoRequestPtr p = *it;
          q_[1].erase(it);
          p->queued = false;
          const size_t skipped = p->chunks.size() - p->next;
          p->next = p->chunks.size();
          if (skipped > 0 && p->remaining.fetch_sub(skipped) == skipped) done_req = std::move(p);
          break;
        }
      }
    }
  }
  if (done_req && done_req->on_done) done_req->on_done(*done_req);
}

void IoPool::run(int id) {
  char name[32]; snprintf(name, sizeof name, "ms.io.%d", id);
  pthread_setname_np(name);
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  // page-aligned scratch so uncached reads can DMA straight into it
  size_t sb = (scratch_ + 16383) & ~(size_t)16383;
  char* scratch = (char*)mmap(nullptr, sb, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (scratch == MAP_FAILED) { perror("io scratch"); abort(); }
  // MACSEEK_IO_BOUNCE=1 (diagnostic): DMA into a private bounce buffer, then CPU-copy into the destination
  static const bool bounce = getenv("MACSEEK_IO_BOUNCE") && atoi(getenv("MACSEEK_IO_BOUNCE")) != 0;
  char* bb = nullptr; size_t bbn = 0;
  for (;;) {
    IoRequestPtr r; size_t idx; bool wake;
    {
      std::unique_lock<std::mutex> lk(mu_);
      idle_++;
      cv_.wait(lk, [&] { return stop_ || !q_[0].empty() || !q_[1].empty(); });
      idle_--;
      if (stop_ && q_[0].empty() && q_[1].empty()) { cv_.notify_all(); break; }
      auto& q = !q_[0].empty() ? q_[0] : q_[1];
      size_t pick = 0;
      // Global gate+up-first priority within demand queue q_[0]: issue all tag==0 (gate+up) chunks across all miss
      // experts in the layer before any expert's tag==1 (down) chunks, so wait_gu() fires as early as possible!
      // (Keep FIFO on q_[1] prefetches so highest-ranked prefetch finishes completely before cancel.)
      static const bool pf_gu2 = !getenv("MACSEEK_IO_PF_GU2") || atoi(getenv("MACSEEK_IO_PF_GU2")) != 0;
      if (!q_[0].empty() && q.size() > 1 && q[0]->chunks[q[0]->next].tag != 0) {
        for (size_t i = 1; i < q.size(); i++) {
          if (q[i]->chunks[q[i]->next].tag == 0) { pick = i; break; }
        }
      } else if (pf_gu2 && q_[0].empty() && q.size() > 1 && q[0]->chunks[q[0]->next].tag != 0) {
        // Top-2 gate+up-first within prefetch queue q_[1] so 2 predicted misses pass wait_gu() in parallel!
        if (q[1]->chunks[q[1]->next].tag == 0) pick = 1;
      }
      r = q[pick];
      idx = r->next++;
      if (r->next == r->chunks.size()) { r->queued = false; q.erase(q.begin() + (ptrdiff_t)pick); }
      wake = idle_ > 0 && (!q_[0].empty() || !q_[1].empty());
    }
    if (wake) cv_.notify_one();   // pass the wake-up on (keeps the submitter's critical path at one wake)
    if (!r->cancelled.load(std::memory_order_acquire)) {
      const IoChunk& c = r->chunks[idx];
      char* dst = c.dst ? c.dst : scratch;
      if (!c.dst && c.len > sb) { fprintf(stderr, "io: chunk %u > scratch %zu\n", c.len, sb); abort(); }
      long long got;
      if (bounce && c.dst) {
        if (c.len > bbn) {
          if (bb) munmap(bb, bbn);
          bbn = ((size_t)c.len + 16383) & ~(size_t)16383;
          bb = (char*)mmap(nullptr, bbn, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        }
        got = pread_full(c.fd, bb, c.len, c.off);
        if (got > 0) memcpy(dst, bb, (size_t)got);
      } else got = pread_full(c.fd, dst, c.len, c.off);
      if (got < 0) { r->errors++; perror("io pread"); }
      else { r->bytes += (uint64_t)got; bytes_ += (uint64_t)got; }
      reads_++;
      if (r->on_chunk) r->on_chunk(*r, idx, dst, got);
      if (c.tag == 0 && r->gu_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1 && r->on_gu_done) r->on_gu_done();
    }
    if (r->remaining.fetch_sub(1) == 1 && r->on_done) r->on_done(*r);
  }
  munmap(scratch, sb);
}

}  // namespace ms
