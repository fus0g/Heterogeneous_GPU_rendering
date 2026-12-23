// The experiment: render -> (hand-off) -> upscale, in each of the conditions.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "vk.hpp"

enum class Mode {
  Native,        // D-GPU renders at output resolution, no upscaling
  Local,         // A : D-GPU renders + upscales
  LocalPresent,  // A': as A, then the output frame is copied to the I-GPU
  Offload        // B/C: D-GPU renders, frame crosses, I-GPU upscales
};
enum class Upscaler { Bilinear, Fsr1 };

struct Window;
struct FrameStats;

struct Config {
  Mode mode = Mode::Offload;
  Upscaler upscaler = Upscaler::Fsr1;
  Transfer transfer = Transfer::HostPtr;
  uint32_t outW = 2560, outH = 1440;
  double scale = 1.5;  // output / render, per axis
  uint32_t aa = 2;
  uint32_t shadow = 8;
  uint32_t inflight = 1;  // 1 = synchronous (B); >1 = pipelined (C)
  uint32_t frames = 300, warmup = 60;
  bool fp16 = false;
  float sharpness = 0.2f;  // RCAS, in stops
  double maxSeconds = 0;  // 0 = no limit; stops a run early (study safeguard)
  bool window = false;
  bool verify = false;
  std::string hashLog;  // check every hand-off byte for byte (slows the run)
  std::string csv, dumpDir;
  std::vector<uint32_t> dumpFrames;
  // demo mode: caller-owned window, richer scene, per-frame hook (return false to stop the run)
  Window* extWindow = nullptr;
  bool demoScene = false;
  std::function<bool(const FrameStats&)> onFrame;
};

struct FrameStats {
  uint32_t frame = 0;
  double render = 0, upscaleD = 0, copyOut = 0;  // D-GPU timestamps, ms
  double memcpyMs = 0;                           // CPU copy (staging only)
  double copyIn = 0, upscaleI = 0;               // I-GPU timestamps, ms
  double dBusy = 0, iBusy = 0;
  double handoffGap = 0;  // D-GPU end -> I-GPU start, calibrated clocks
  double latency = 0;     // CPU starts recording -> output observed complete
  double frameTime = 0;   // interval between consecutive completions
  uint64_t hash = 0;      // --verify: hash of the D-GPU's output
};

struct RunResult {
  std::vector<FrameStats> frames;  // warm-up removed
  std::vector<uint64_t> hashes;    // --verify: every frame, warm-up included
  uint32_t renderW = 0, renderH = 0;
  uint64_t transferBytes = 0;
  uint32_t verified = 0, corrupted = 0;  // frames checked / frames that differed
  uint64_t worstBytes = 0;               // most differing bytes in one frame
};

RunResult runExperiment(VkInstance inst, Gpu& dgpu, Gpu& igpu, const Config& cfg);
const char* modeName(Mode m);

// probe.cpp
int runProbe(Gpu& dgpu, Gpu& igpu);

// demo.cpp: live showcase (needs GLFW)
int runDemo(VkInstance inst, Gpu& dgpu, Gpu& igpu, Config base, double dwellSeconds, int startMode);
