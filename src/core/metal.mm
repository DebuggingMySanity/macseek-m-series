#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "core/metal.hpp"
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <map>

namespace ms {

void* Buffer::cpu() const { return (char*)[(__bridge id<MTLBuffer>)buf contents] + off; }

static uint64_t fnv1a_64(const void* data, size_t len, uint64_t h = 1469598103934665603ull) {
  const uint8_t* p = (const uint8_t*)data;
  for (size_t i = 0; i < len; i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

static void mkdir_p(const std::string& dir) {
  for (size_t i = 1; i <= dir.size(); i++) {
    if (i == dir.size() || dir[i] == '/') mkdir(dir.substr(0, i).c_str(), 0755);
  }
}

struct Device::Impl {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLLibrary> lib;
  id<MTLBinaryArchive> archive;
  id<MTLResidencySet> res_set;
  std::string archive_path;
  bool archive_dirty = false;
  std::mutex mu;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
  std::vector<id<MTLBuffer>> owned;
};

Device& Device::get() { static Device d; return d; }

Device::Device() : p(new Impl) {
  p->dev = MTLCreateSystemDefaultDevice();
  if (!p->dev) { fprintf(stderr, "macseek: no Metal device\n"); abort(); }
  p->q = [p->dev newCommandQueueWithMaxCommandBufferCount:64];
  if (getenv("MACSEEK_RESIDENCY_SET") && atoi(getenv("MACSEEK_RESIDENCY_SET")) != 0) {
    if (@available(macOS 15.0, *)) {
      MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
      rd.initialCapacity = 64;
      NSError* rerr = nil;
      p->res_set = [p->dev newResidencySetWithDescriptor:rd error:&rerr];
      if (p->res_set) [p->q addResidencySet:p->res_set];
    }
  }
  const char* path = getenv("MACSEEK_METALLIB");
#ifdef MACSEEK_METALLIB
  if (!path) path = MACSEEK_METALLIB;
#endif
  NSError* err = nil;
  uint64_t sig = 1469598103934665603ull;
  if (path) {
    NSString* ps = [NSString stringWithUTF8String:path];
    if ([ps hasSuffix:@".metallib"]) {
      NSData* raw = [NSData dataWithContentsOfFile:ps];
      if (raw) sig = fnv1a_64(raw.bytes, raw.length, sig);
      p->lib = [p->dev newLibraryWithURL:[NSURL fileURLWithPath:ps] error:&err];
    } else {  // bundled source from metalc: compile once at startup (Metal 4, fast math)
      NSString* src = [NSString stringWithContentsOfFile:ps encoding:NSUTF8StringEncoding error:&err];
      if (src) {
        NSData* d = [src dataUsingEncoding:NSUTF8StringEncoding];
        sig = fnv1a_64(d.bytes, d.length, sig);
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        o.mathMode = MTLMathModeFast;
        p->lib = [p->dev newLibraryWithSource:src options:o error:&err];
      }
    }
  }
  if (!p->lib) fprintf(stderr, "macseek: warning: metallib not loaded (%s): %s\n", path ? path : "(none)",
                       err ? err.localizedDescription.UTF8String : "");

  // Persistent MTLBinaryArchive for compiled pipelines (MACSEEK_SHADER_CACHE=0 disables)
  const char* sc_env = getenv("MACSEEK_SHADER_CACHE");
  const bool sc_on = !sc_env || (std::string(sc_env) != "0");
  if (sc_on && p->lib) {
    const char* dname = p->dev.name.UTF8String;
    const char* osver = [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String;
    if (dname) sig = fnv1a_64(dname, strlen(dname), sig);
    if (osver) sig = fnv1a_64(osver, strlen(osver), sig);
    std::string dir;
    if (sc_env && *sc_env && std::string(sc_env) != "1") dir = sc_env;
    else {
      const char* home = getenv("HOME");
      dir = std::string(home ? home : "/tmp") + "/.cache/macseek";
    }
    mkdir_p(dir);
    char fname[64];
    snprintf(fname, sizeof fname, "/pipelines-%016llx.metallib", (unsigned long long)sig);
    p->archive_path = dir + fname;
    MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
    struct stat st;
    if (stat(p->archive_path.c_str(), &st) == 0 && st.st_size > 0) {
      ad.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p->archive_path.c_str()]];
    }
    NSError* aerr = nil;
    p->archive = [p->dev newBinaryArchiveWithDescriptor:ad error:&aerr];
    if (!p->archive && ad.url) {  // stale or corrupt archive: start fresh
      ad.url = nil;
      p->archive = [p->dev newBinaryArchiveWithDescriptor:ad error:&aerr];
    }
    if (p->archive) atexit([] { Device::get().flush_shader_cache(); });
  }
}

void Device::flush_shader_cache() {
  std::lock_guard<std::mutex> g(p->mu);
  if (!p->archive || !p->archive_dirty || p->archive_path.empty()) return;
  std::string tmp = p->archive_path + ".tmp." + std::to_string((long)getpid());
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp.c_str()]];
  NSError* err = nil;
  if ([p->archive serializeToURL:url error:&err]) {
    rename(tmp.c_str(), p->archive_path.c_str());
    p->archive_dirty = false;
  } else {
    unlink(tmp.c_str());
  }
}

bool Device::add_resident(const std::vector<Buffer>& bufs) {
  if (!p->res_set) return false;
  if (@available(macOS 15.0, *)) {
    std::lock_guard<std::mutex> g(p->mu);
    for (auto& b : bufs) if (b.buf) [p->res_set addAllocation:(__bridge id<MTLBuffer>)b.buf];
    [p->res_set commit];
    return true;
  }
  return false;
}

void Device::remove_resident(const std::vector<Buffer>& bufs) {
  if (!p->res_set) return;
  if (@available(macOS 15.0, *)) {
    std::lock_guard<std::mutex> g(p->mu);
    for (auto& b : bufs) if (b.buf) [p->res_set removeAllocation:(__bridge id<MTLBuffer>)b.buf];
    [p->res_set commit];
  }
}

Buffer Device::alloc(size_t bytes, const char* label, bool prefault) {
  id<MTLBuffer> b = [p->dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  if (!b) { fprintf(stderr, "macseek: alloc of %zu bytes failed\n", bytes); abort(); }
  if (label) b.label = [NSString stringWithUTF8String:label];
  if (prefault && bytes) memset(b.contents, 0, bytes);
  std::lock_guard<std::mutex> g(p->mu);
  p->owned.push_back(b);
  return Buffer{(__bridge void*)b, 0, bytes};
}

Buffer Device::wrap(void* ptr, size_t bytes, const char* label) {
  id<MTLBuffer> b = [p->dev newBufferWithBytesNoCopy:ptr length:bytes options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil];
  if (!b) { fprintf(stderr, "macseek: wrap of %zu bytes failed (page aligned? <= maxBufferLength?)\n", bytes); abort(); }
  if (label) b.label = [NSString stringWithUTF8String:label];
  std::lock_guard<std::mutex> g(p->mu);
  p->owned.push_back(b);
  return Buffer{(__bridge void*)b, 0, bytes};
}

void Device::release(Buffer& b) {
  std::lock_guard<std::mutex> g(p->mu);
  for (size_t i = 0; i < p->owned.size(); i++)
    if ((__bridge void*)p->owned[i] == b.buf) { p->owned.erase(p->owned.begin() + i); break; }
  b = Buffer{};
}

void* Device::pipeline(const std::string& fn) { return pipeline(fn, {}); }

void* Device::pipeline(const std::string& fn, const std::vector<std::pair<int, int>>& consts) {
  std::string key = fn;
  for (auto& c : consts) key += "|" + std::to_string(c.first) + "=" + std::to_string(c.second);
  std::lock_guard<std::mutex> g(p->mu);
  auto it = p->psos.find(key);
  if (it != p->psos.end()) return (__bridge void*)it->second;
  NSError* err = nil;
  id<MTLFunction> f;
  if (consts.empty()) {
    f = [p->lib newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()]];
  } else {
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    for (auto& c : consts) { int v = c.second; [cv setConstantValue:&v type:MTLDataTypeInt atIndex:c.first]; }
    f = [p->lib newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()] constantValues:cv error:&err];
  }
  if (!f) { fprintf(stderr, "macseek: kernel '%s' not found in metallib %s\n", fn.c_str(), err ? err.localizedDescription.UTF8String : ""); abort(); }
  id<MTLComputePipelineState> pso = nil;
  if (p->archive) {
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = f;
    desc.binaryArchives = @[p->archive];
    // Try archive hit first via FailOnBinaryArchiveMiss; if miss, compile and add to archive
    pso = [p->dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
    if (!pso) {
      pso = [p->dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
      if (pso) {
        NSError* aerr = nil;
        if ([p->archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) p->archive_dirty = true;
      }
    }
  } else {
    pso = [p->dev newComputePipelineStateWithFunction:f error:&err];
  }
  if (!pso) { fprintf(stderr, "macseek: pipeline '%s' failed: %s\n", fn.c_str(), err ? err.localizedDescription.UTF8String : ""); abort(); }
  p->psos[key] = pso;
  return (__bridge void*)pso;
}

void* Device::device() { return (__bridge void*)p->dev; }
void* Device::queue() { return (__bridge void*)p->q; }
size_t Device::max_buffer_length() const { return p->dev.maxBufferLength; }
size_t Device::recommended_working_set() const { return p->dev.recommendedMaxWorkingSetSize; }

struct Enc::Impl {
  id<MTLCommandBuffer> cb;
  id<MTLComputeCommandEncoder> ce;
  bool committed = false, waited = false;
};
EncStats& enc_stats() { static EncStats s; return s; }
static bool g_enc_dirty = false;

Enc::Enc() : p(new Impl) {
  id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)Device::get().queue();
  p->cb = [q commandBufferWithUnretainedReferences];
  p->ce = [p->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  enc_stats().encoders++;
}
Enc::Enc(bool open_encoder) : p(new Impl) {
  id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)Device::get().queue();
  p->cb = [q commandBufferWithUnretainedReferences];
  p->ce = open_encoder ? [p->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
  if (open_encoder) enc_stats().encoders++;
}
void Enc::enqueue() { [p->cb enqueue]; }
Enc::~Enc() { if (!p->waited) wait(); delete p; }
void Enc::set_pipeline(const char* fn) { set_pipeline(Device::get().pipeline(fn)); }
void Enc::set_pipeline(void* pso) { [p->ce setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso]; }
void Enc::set_buffer(int i, const Buffer& b) { [p->ce setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:i]; }
void Enc::set_bytes(int i, const void* d, size_t n) { [p->ce setBytes:d length:n atIndex:i]; }
void Enc::set_threadgroup_memory(int i, size_t n) { [p->ce setThreadgroupMemoryLength:(n + 15) / 16 * 16 atIndex:i]; }
void Enc::dispatch_groups(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
  [p->ce dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
  enc_stats().dispatches++; g_enc_dirty = true;
}
void Enc::dispatch_indirect(const Buffer& indirect, size_t offset, uint32_t tx, uint32_t ty, uint32_t tz) {
  [p->ce dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>)indirect.buf
                           indirectBufferOffset:indirect.off + offset
                          threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
  enc_stats().dispatches++; g_enc_dirty = true;
}
void Enc::dispatch_threads(uint32_t nx, uint32_t ny, uint32_t nz, uint32_t tx, uint32_t ty, uint32_t tz) {
  [p->ce dispatchThreads:MTLSizeMake(nx, ny, nz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
  enc_stats().dispatches++; g_enc_dirty = true;
}
void Enc::barrier() {
  [p->ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
  enc_stats().barriers++; if (g_enc_dirty) enc_stats().stages++;
  g_enc_dirty = false;
}
void Enc::use_resources(const std::vector<Buffer>& bufs) {
  id<MTLResource> stack[16];
  size_t n = 0;
  if (bufs.size() <= 16) {
    for (auto& b : bufs) if (b.buf) stack[n++] = (__bridge id<MTLBuffer>)b.buf;
    if (n) [p->ce useResources:stack count:n usage:MTLResourceUsageRead];
    return;
  }
  std::vector<id<MTLResource>> r;
  r.reserve(bufs.size());
  for (auto& b : bufs) if (b.buf) r.push_back((__bridge id<MTLBuffer>)b.buf);
  if (!r.empty()) [p->ce useResources:r.data() count:r.size() usage:MTLResourceUsageRead];
}
void Enc::end_encoder() { if (p->ce) { [p->ce endEncoding]; p->ce = nil; } }
void Enc::begin_encoder() {
  if (!p->ce) { p->ce = [p->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; enc_stats().encoders++; g_enc_dirty = false; }
}
void Enc::commit() { if (!p->committed) { end_encoder(); [p->cb commit]; p->committed = true; } }
void Enc::discard() { if (!p->committed) { end_encoder(); p->committed = true; p->waited = true; } }
void Enc::wait() {
  commit();
  if (!p->waited) {
    [p->cb waitUntilCompleted];
    p->waited = true;
    if (p->cb.status == MTLCommandBufferStatusError) {
      fprintf(stderr, "macseek: GPU error: %s\n", p->cb.error.localizedDescription.UTF8String); abort();
    }
  }
}
double Enc::gpu_ms() const { double s = p->cb.GPUStartTime, e = p->cb.GPUEndTime; return (s > 0 && e >= s) ? (e - s) * 1e3 : 0.0; }
void* Enc::encoder() { return (__bridge void*)p->ce; }
void* Enc::cmdbuf() { return (__bridge void*)p->cb; }

}  // namespace ms
