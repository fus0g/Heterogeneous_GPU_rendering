#include "pipeline.hpp"
#ifdef EMBED_SPV
#include "embedded_spv.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>

#include "window.hpp"

#define A_CPU 1
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#include "ffx_a.h"
#include "ffx_fsr1.h"
#pragma GCC diagnostic pop

const char* modeName(Mode m) {
  switch (m) {
    case Mode::Native: return "native";
    case Mode::Local: return "local";
    case Mode::LocalPresent: return "local-present";
    default: return "offload";
  }
}

namespace {

// ---- compute passes -------------------------------------------------------
struct Passes {
  const Gpu* g = nullptr;
  VkDescriptorSetLayout setLayout{};
  VkPipelineLayout layout{};
  VkDescriptorPool pool{};
  VkSampler sampler{};
  VkPipeline scene{}, bilinear{}, easu{}, rcas{};

  static std::vector<uint32_t> readSpv(const std::string& name) {
#ifdef EMBED_SPV
    for (const auto& e : kEmbeddedSpv)
      if (name == e.name) return std::vector<uint32_t>(e.data, e.data + e.words);
    throw std::runtime_error("embedded shader missing: " + name);
#else
    std::string path = std::string(SHADER_DIR) + "/" + name + ".spv";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> code(size_t(n) / 4);
    size_t got = std::fread(code.data(), 4, code.size(), f);
    std::fclose(f);
    if (got != code.size()) throw std::runtime_error("short read: " + path);
    return code;
#endif
  }

  VkPipeline make(const std::string& name) {
    auto code = readSpv(name);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = code.size() * 4;
    mi.pCode = code.data();
    VkShaderModule mod;
    VK(vkCreateShaderModule(g->dev, &mi, nullptr, &mod));
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkPipeline p;
    VK(vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
    vkDestroyShaderModule(g->dev, mod, nullptr);
    return p;
  }

  void init(const Gpu& gpu, bool fp16, uint32_t maxSets, bool demo = false) {
    g = &gpu;
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 2;
    li.pBindings = b;
    VK(vkCreateDescriptorSetLayout(g->dev, &li, nullptr, &setLayout));
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &setLayout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pc;
    VK(vkCreatePipelineLayout(g->dev, &pl, nullptr, &layout));
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, maxSets},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxSets}};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = maxSets;
    dp.poolSizeCount = 2;
    dp.pPoolSizes = ps;
    VK(vkCreateDescriptorPool(g->dev, &dp, nullptr, &pool));
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK(vkCreateSampler(g->dev, &si, nullptr, &sampler));
    if (fp16 && !g->hasFp16)
      throw std::runtime_error(std::string(g->props.deviceName) + " lacks FP16");
    const char* prec = fp16 ? "fp16" : "fp32";
    scene = make(demo ? "scene_demo" : "scene");
    bilinear = make("bilinear");
    easu = make(std::string("easu_") + prec);
    rcas = make(std::string("rcas_") + prec);
  }

  VkDescriptorSet set(const Image* in, const Image& out) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &setLayout;
    VkDescriptorSet s;
    VK(vkAllocateDescriptorSets(g->dev, &ai, &s));
    VkDescriptorImageInfo oi{VK_NULL_HANDLE, out.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ii{sampler, in ? in->view : VK_NULL_HANDLE,
                             VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstSet = s;
    w[0].dstBinding = 1;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[0].pImageInfo = &oi;
    w[1] = w[0];
    w[1].dstBinding = 0;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[1].pImageInfo = &ii;
    vkUpdateDescriptorSets(g->dev, in ? 2 : 1, w, 0, nullptr);
    return s;
  }

  void run(VkCommandBuffer c, VkPipeline p, VkDescriptorSet s, const void* push,
           uint32_t pushSize, uint32_t w, uint32_t h) const {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &s, 0, nullptr);
    if (pushSize)
      vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, push);
    vkCmdDispatch(c, (w + 7) / 8, (h + 7) / 8, 1);
  }

  void destroy() {
    if (!g) return;
    for (VkPipeline p : {scene, bilinear, easu, rcas}) vkDestroyPipeline(g->dev, p, nullptr);
    vkDestroySampler(g->dev, sampler, nullptr);
    vkDestroyDescriptorPool(g->dev, pool, nullptr);
    vkDestroyPipelineLayout(g->dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(g->dev, setLayout, nullptr);
  }
};

// Upscaling chain on one device: low -> (EASU -> mid -> RCAS) -> out.
struct Upscale {
  Image low, mid, out;
  VkDescriptorSet easu{}, rcas{}, bilinear{};

  void init(Passes& p, uint32_t lw, uint32_t lh, uint32_t ow, uint32_t oh) {
    low = createImage(*p.g, lw, lh);
    mid = createImage(*p.g, ow, oh);
    out = createImage(*p.g, ow, oh);
    easu = p.set(&low, mid);
    rcas = p.set(&mid, out);
    bilinear = p.set(&low, out);
  }

  void record(VkCommandBuffer c, const Passes& p, const Config& cfg) const {
    if (cfg.upscaler == Upscaler::Bilinear) {
      p.run(c, p.bilinear, bilinear, nullptr, 0, out.w, out.h);
      return;
    }
    AU1 con[16];
    FsrEasuCon(con, con + 4, con + 8, con + 12, AF1(low.w), AF1(low.h), AF1(low.w),
               AF1(low.h), AF1(out.w), AF1(out.h));
    p.run(c, p.easu, easu, con, 64, out.w, out.h);
    fullBarrier(c);
    AU1 rc[4];
    FsrRcasCon(rc, cfg.sharpness);
    p.run(c, p.rcas, rcas, rc, 16, out.w, out.h);
  }

  void destroy(const Gpu& g) {
    low.destroy(g);
    mid.destroy(g);
    out.destroy(g);
  }
};

enum { D_START, D_RENDER, D_UPSCALE, D_END, D_COUNT };
enum { I_START, I_COPY, I_END, I_COUNT };

struct Slot {
  Upscale d, i;
  Image dScene;  // native mode renders straight to output size
  VkDescriptorSet sceneSet{};
  CrossBuffer cross;
  Buffer readback;
  Buffer dVerify, iVerify;  // --verify: the payload as sent and as received
  VkCommandBuffer dCmd{}, iCmd{};
  VkFence dFence{}, iFence{};
  VkQueryPool dQuery{}, iQuery{};
  uint32_t frame = 0;
  uint64_t startNs = 0;
};

struct SlotQueue {
  std::mutex m;
  std::condition_variable cv;
  std::deque<Slot*> q;
  bool closed = false;
  void push(Slot* s) {
    {
      std::lock_guard<std::mutex> l(m);
      q.push_back(s);
    }
    cv.notify_one();
  }
  Slot* pop() {
    std::unique_lock<std::mutex> l(m);
    cv.wait(l, [&] { return !q.empty() || closed; });
    if (q.empty()) return nullptr;
    Slot* s = q.front();
    q.pop_front();
    return s;
  }
  void close() {
    {
      std::lock_guard<std::mutex> l(m);
      closed = true;
    }
    cv.notify_all();
  }
};

VkQueryPool queryPool(const Gpu& g, uint32_t n) {
  VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  ci.queryCount = n;
  VkQueryPool q;
  VK(vkCreateQueryPool(g.dev, &ci, nullptr, &q));
  return q;
}

void stamp(VkCommandBuffer c, VkQueryPool q, uint32_t i) {
  vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, q, i);
}

struct Experiment {
  const Config& cfg;
  Gpu& D;
  Gpu& I;
  Passes dp, ip;
  std::vector<std::unique_ptr<Slot>> slots;
  uint32_t lw = 0, lh = 0;
  bool crosses;
  size_t crossBytes = 0;
  Window* window = nullptr;
  uint64_t lastDone = 0;
  uint32_t verified = 0, corrupted = 0;
  uint64_t worstBytes = 0;

  Experiment(const Config& c, Gpu& d, Gpu& i)
      : cfg(c), D(d), I(i),
        crosses(c.mode == Mode::Offload || c.mode == Mode::LocalPresent) {
    if (cfg.mode == Mode::Native) {
      lw = cfg.outW;
      lh = cfg.outH;
    } else {
      lw = uint32_t(std::lround(cfg.outW / cfg.scale));
      lh = uint32_t(std::lround(cfg.outH / cfg.scale));
    }
    if (cfg.mode == Mode::Offload) crossBytes = size_t(lw) * lh * 4;
    if (cfg.mode == Mode::LocalPresent) crossBytes = size_t(cfg.outW) * cfg.outH * 4;
  }

  void init() {
    dp.init(D, cfg.fp16, 4 * cfg.inflight, cfg.demoScene);
    ip.init(I, cfg.fp16 && cfg.mode == Mode::Offload, 4 * cfg.inflight);
    const VkMemoryPropertyFlags host =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t k = 0; k < cfg.inflight; k++) {
      slots.push_back(std::make_unique<Slot>());
      Slot& s = *slots.back();
      s.d.init(dp, lw, lh, cfg.outW, cfg.outH);
      s.i.init(ip, lw, lh, cfg.outW, cfg.outH);
      s.sceneSet = dp.set(nullptr, cfg.mode == Mode::Native ? s.d.out : s.d.low);
      if (crosses) s.cross = createCrossBuffer(D, I, crossBytes, cfg.transfer);
      const Gpu& finalGpu = finalOnI() ? I : D;
      if (!cfg.dumpFrames.empty())
        s.readback = createBuffer(finalGpu, VkDeviceSize(cfg.outW) * cfg.outH * 4, host,
                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
      if (cfg.verify) {
        s.dVerify = createBuffer(D, verifyBytes(), host, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (crosses)
          s.iVerify = createBuffer(I, crossBytes, host, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
      }
      s.dCmd = allocCmd(D);
      s.iCmd = allocCmd(I);
      s.dFence = createFence(D);
      s.iFence = createFence(I);
      s.dQuery = queryPool(D, D_COUNT);
      s.iQuery = queryPool(I, I_COUNT);
      // One-time transition of every image to GENERAL.
      beginCmd(s.dCmd);
      for (VkImage img : {s.d.low.img, s.d.mid.img, s.d.out.img}) toGeneral(s.dCmd, img);
      submitCmd(D, s.dCmd, s.dFence);
      waitFence(D, s.dFence);
      beginCmd(s.iCmd);
      for (VkImage img : {s.i.low.img, s.i.mid.img, s.i.out.img}) toGeneral(s.iCmd, img);
      submitCmd(I, s.iCmd, s.iFence);
      waitFence(I, s.iFence);
    }
  }

  bool finalOnI() const { return crosses; }
  // Without a hand-off, --verify still captures the D-GPU's final image so its
  // per-frame hash can be compared across runs.
  size_t verifyBytes() const { return crosses ? crossBytes : size_t(cfg.outW) * cfg.outH * 4; }
  bool wantsDump(uint32_t frame) const {
    return std::find(cfg.dumpFrames.begin(), cfg.dumpFrames.end(), frame) !=
           cfg.dumpFrames.end();
  }

  // Stage 1: D-GPU work for one frame. Does not wait.
  void produce(Slot& s, uint32_t frame) {
    s.frame = frame;
    s.startNs = hostNowNs();
    VkCommandBuffer c = s.dCmd;
    beginCmd(c);
    vkCmdResetQueryPool(c, s.dQuery, 0, D_COUNT);
    stamp(c, s.dQuery, D_START);
    fullBarrier(c);
    // Animation time follows the measured-frame index so dumps are comparable.
    struct {
      uint32_t frame, aa, shadow, pad;
    } pc{frame, cfg.aa, cfg.shadow, 0};
    const Image& target = cfg.mode == Mode::Native ? s.d.out : s.d.low;
    dp.run(c, dp.scene, s.sceneSet, &pc, sizeof pc, target.w, target.h);
    fullBarrier(c);
    stamp(c, s.dQuery, D_RENDER);
    if (cfg.mode == Mode::Local || cfg.mode == Mode::LocalPresent) {
      s.d.record(c, dp, cfg);
      fullBarrier(c);
    }
    stamp(c, s.dQuery, D_UPSCALE);
    if (crosses) {
      const Image& payload = cfg.mode == Mode::Offload ? s.d.low : s.d.out;
      copyImageToBuffer(c, payload, s.cross.src.buf);
      if (cfg.verify) copyImageToBuffer(c, payload, s.dVerify.buf);
      hostBarrier(c);
    } else {
      if (cfg.verify) copyImageToBuffer(c, s.d.out, s.dVerify.buf);
      if (wantsDump(frame)) copyImageToBuffer(c, s.d.out, s.readback.buf);
      if (cfg.verify || wantsDump(frame)) hostBarrier(c);
    }
    stamp(c, s.dQuery, D_END);
    submitCmd(D, c, s.dFence);
  }

  // Stage 2: wait for the D-GPU, hand over, upscale on the I-GPU, collect stats.
  bool consume(Slot& s, FrameStats& st) {
    st.frame = s.frame;
    waitFence(D, s.dFence);
    uint64_t d[D_COUNT];
    VK(vkGetQueryPoolResults(D.dev, s.dQuery, 0, D_COUNT, sizeof d, d, 8,
                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    st.render = D.ticksToMs(d[D_START], d[D_RENDER]);
    st.upscaleD = D.ticksToMs(d[D_RENDER], d[D_UPSCALE]);
    st.copyOut = D.ticksToMs(d[D_UPSCALE], d[D_END]);
    st.dBusy = D.ticksToMs(d[D_START], d[D_END]);

    if (cfg.verify) {  // FNV-1a of what the D-GPU produced this frame
      uint64_t h = 1469598103934665603ull;
      const auto* p = static_cast<const uint8_t*>(s.dVerify.map);
      for (size_t k = 0, n = verifyBytes(); k < n; k++) h = (h ^ p[k]) * 1099511628211ull;
      st.hash = h;
    }
    bool open = true;
    if (crosses) {
      if (cfg.transfer == Transfer::Staging) {
        uint64_t t0 = hostNowNs();
        std::memcpy(s.cross.dst.map, s.cross.src.map, crossBytes);
        st.memcpyMs = double(hostNowNs() - t0) * 1e-6;
      }
      VkCommandBuffer c = s.iCmd;
      beginCmd(c);
      vkCmdResetQueryPool(c, s.iQuery, 0, I_COUNT);
      stamp(c, s.iQuery, I_START);
      fullBarrier(c);
      const Image& dst = cfg.mode == Mode::Offload ? s.i.low : s.i.out;
      copyBufferToImage(c, s.cross.dst.buf, dst);
      fullBarrier(c);
      if (cfg.verify) {
        copyImageToBuffer(c, dst, s.iVerify.buf);
        fullBarrier(c);
      }
      stamp(c, s.iQuery, I_COPY);
      if (cfg.mode == Mode::Offload) {
        s.i.record(c, ip, cfg);
        fullBarrier(c);
      }
      stamp(c, s.iQuery, I_END);
      if (wantsDump(s.frame)) {
        copyImageToBuffer(c, s.i.out, s.readback.buf);
        hostBarrier(c);
      }
      submitCmd(I, c, s.iFence);
      waitFence(I, s.iFence);
      uint64_t i[I_COUNT];
      VK(vkGetQueryPoolResults(I.dev, s.iQuery, 0, I_COUNT, sizeof i, i, 8,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (cfg.verify) {
        verified++;
        if (std::memcmp(s.dVerify.map, s.iVerify.map, crossBytes) != 0) {
          const auto* a = static_cast<const uint8_t*>(s.dVerify.map);
          const auto* b = static_cast<const uint8_t*>(s.iVerify.map);
          uint64_t n = 0;
          for (size_t k = 0; k < crossBytes; k++) n += a[k] != b[k];
          corrupted++;
          worstBytes = std::max(worstBytes, n);
        }
      }
      st.copyIn = I.ticksToMs(i[I_START], i[I_COPY]);
      st.upscaleI = I.ticksToMs(i[I_COPY], i[I_END]);
      st.iBusy = I.ticksToMs(i[I_START], i[I_END]);
      if (D.hasCalibrated && I.hasCalibrated)
        st.handoffGap =
            double(int64_t(I.toHostNs(i[I_START]) - D.toHostNs(d[D_END]))) * 1e-6;
    }
    uint64_t now = hostNowNs();
    st.latency = double(now - s.startNs) * 1e-6;
    st.frameTime = lastDone ? double(now - lastDone) * 1e-6 : 0;
    lastDone = now;

    if (wantsDump(s.frame)) dump(s);
    if (window) {
      if (finalOnI()) {
        open = windowPresent(window, I, s.i.out);
      } else {
        throw std::runtime_error("--window needs --mode offload or local-present");
      }
    }
    // Refresh clock calibration now and then to bound drift. D-GPU calibration
    // is read only by this thread.
    if (s.frame % 64 == 63) {
      D.calibrate();
      I.calibrate();
    }
    return open;
  }

  void dump(const Slot& s) const {
    std::string path = cfg.dumpDir + "/frame_" + std::to_string(s.frame) + ".ppm";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fprintf(f, "P6\n%u %u\n255\n", cfg.outW, cfg.outH);
    const auto* p = static_cast<const uint8_t*>(s.readback.map);
    std::vector<uint8_t> row(size_t(cfg.outW) * 3);
    for (uint32_t y = 0; y < cfg.outH; y++) {
      for (uint32_t x = 0; x < cfg.outW; x++)
        std::memcpy(&row[size_t(x) * 3], p + (size_t(y) * cfg.outW + x) * 4, 3);
      std::fwrite(row.data(), 1, row.size(), f);
    }
    std::fclose(f);
  }

  void destroy() {
    vkDeviceWaitIdle(D.dev);
    vkDeviceWaitIdle(I.dev);
    for (auto& s : slots) {
      s->d.destroy(D);
      s->i.destroy(I);
      s->cross.destroy(D, I);
      s->readback.destroy(finalOnI() ? I : D);
      s->dVerify.destroy(D);
      s->iVerify.destroy(I);
      vkDestroyFence(D.dev, s->dFence, nullptr);
      vkDestroyFence(I.dev, s->iFence, nullptr);
      vkDestroyQueryPool(D.dev, s->dQuery, nullptr);
      vkDestroyQueryPool(I.dev, s->iQuery, nullptr);
      vkFreeCommandBuffers(D.dev, D.pool, 1, &s->dCmd);
      vkFreeCommandBuffers(I.dev, I.pool, 1, &s->iCmd);
    }
    slots.clear();
    dp.destroy();
    ip.destroy();
  }
};

}  // namespace

RunResult runExperiment(VkInstance inst, Gpu& D, Gpu& I, const Config& cfg) {
  if (cfg.inflight < 1 || cfg.inflight > 8) throw std::runtime_error("inflight must be 1..8");
  Experiment e(cfg, D, I);
  e.init();
  const bool ownWindow = !cfg.extWindow && cfg.window;
  if (cfg.extWindow) e.window = cfg.extWindow;
  else if (cfg.window) e.window = windowCreate(inst, I, 1280, 720);

  RunResult res;
  res.renderW = e.lw;
  res.renderH = e.lh;
  res.transferBytes = e.crossBytes;
  const uint32_t total = cfg.warmup + cfg.frames;
  res.frames.reserve(std::min<uint32_t>(cfg.frames, 100000));

  const uint64_t runStartNs = hostNowNs();
  uint64_t titleNs = hostNowNs();
  uint32_t titleFrames = 0;
  // Returns false when the user closes the window.
  auto finish = [&](Slot& s) {
    FrameStats st;
    bool open = e.consume(s, st);
    if (cfg.maxSeconds > 0 && double(hostNowNs() - runStartNs) * 1e-9 > cfg.maxSeconds) open = false;
    if (s.frame >= cfg.warmup && !cfg.onFrame) res.frames.push_back(st);
    if (s.frame >= cfg.warmup && cfg.onFrame && !cfg.onFrame(st)) open = false;
    if (cfg.verify) res.hashes.push_back(st.hash);
    if (e.window && ++titleFrames && hostNowNs() - titleNs > 500'000'000ull) {
      double fps = titleFrames * 1e9 / double(hostNowNs() - titleNs);
      char buf[160];
      std::snprintf(buf, sizeof buf, "%s | inflight %u | %ux%u -> %ux%u | %.0f fps",
                    modeName(cfg.mode), cfg.inflight, e.lw, e.lh, cfg.outW, cfg.outH, fps);
      windowTitle(e.window, buf);
      titleNs = hostNowNs();
      titleFrames = 0;
    }
    return open;
  };

  if (cfg.inflight == 1) {
    // Synchronous: one frame completes end to end before the next starts.
    for (uint32_t f = 0; f < total; f++) {
      e.produce(*e.slots[0], f);
      if (!finish(*e.slots[0])) break;
    }
  } else {
    // Pipelined: a producer thread feeds the D-GPU while this thread drives
    // the I-GPU. The slot ring bounds the queue depth (and thus latency).
    SlotQueue freeQ, readyQ;
    for (auto& s : e.slots) freeQ.push(s.get());
    std::exception_ptr producerError, consumerError;
    std::thread producer([&] {
      try {
        for (uint32_t f = 0; f < total; f++) {
          Slot* s = freeQ.pop();
          if (!s) break;
          e.produce(*s, f);
          readyQ.push(s);
        }
      } catch (...) {
        producerError = std::current_exception();
      }
      readyQ.close();
    });
    try {
      while (Slot* s = readyQ.pop()) {
        if (!finish(*s)) break;
        freeQ.push(s);
      }
    } catch (...) {
      consumerError = std::current_exception();
    }
    freeQ.close();
    producer.join();
    if (producerError) std::rethrow_exception(producerError);
    if (consumerError) std::rethrow_exception(consumerError);
  }

  if (ownWindow) windowDestroy(e.window, I);
  res.verified = e.verified;
  res.corrupted = e.corrupted;
  res.worstBytes = e.worstBytes;
  e.destroy();
  return res;
}
