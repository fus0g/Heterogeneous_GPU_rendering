// Live showcase: runs the three set-ups in turn on screen (a short guided test), then shows a
// result screen that says in plain words which one was fastest. The window is presented by the
// I-GPU (like a laptop panel).
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <numeric>

#include "hud.hpp"
#include "pipeline.hpp"
#include "window.hpp"

namespace {
struct ModeInfo {
  const char* title;
  const char* what;
  const char* caption;
  Mode mode;
  uint32_t inflight;
};
const ModeInfo kModes[3] = {
    {"D-GPU only", "The discrete GPU does all the work",
     "One GPU draws and enlarges each frame, then hands it to the screen.",
     Mode::LocalPresent, 1},
    {"Synchronous offload", "The integrated GPU enlarges the image, but the two GPUs take turns",
     "One GPU waits while the other works, then they swap.", Mode::Offload, 1},
    {"Pipelined offload", "Both GPUs work at the same time on different frames",
     "While one GPU enlarges frame N, the other already draws frame N+1.", Mode::Offload, 2},
};

std::string fmtS(const char* f, ...) __attribute__((format(gnu_printf, 1, 2)));
std::string fmtS(const char* f, ...) {
  char buf[256];
  va_list a;
  va_start(a, f);
  std::vsnprintf(buf, sizeof buf, f, a);
  va_end(a);
  return buf;
}

// Turns the three measurements into the sentences on the result screen.
void describe(HudData& h) {
  const double A = h.modeFps[0], B = h.modeFps[1], C = h.modeFps[2];
  h.best = int(std::max_element(h.modeFps, h.modeFps + 3) - h.modeFps);
  const double pct = A > 0 ? (C / A - 1) * 100 : 0;
  if (h.best == 2 && pct >= 1.0) {
    h.verdict = fmtS("Pipelined offload was %.0f%% faster than using only the discrete GPU", pct);
    h.verdictSub = fmtS("%.0f against %.0f frames per second, on this computer.", C, A);
  } else if (h.best == 2) {
    h.verdict = "Pipelined offload and the discrete GPU alone performed about the same";
    h.verdictSub = fmtS("%.0f against %.0f frames per second, within 1%%.", C, A);
  } else if (h.best == 0) {
    h.verdict = "Using only the discrete GPU was fastest on this computer";
    h.verdictSub = fmtS("Sharing the work did not pay off: %.0f frames per second against %.0f at best.", A, std::max(B, C));
  } else {
    h.verdict = "Synchronous offload was fastest on this computer";
    h.verdictSub = fmtS("%.0f against %.0f frames per second for the discrete GPU alone.", B, A);
  }
}
}  // namespace

int runDemo(VkInstance inst, Gpu& D, Gpu& I, Config base, double dwell, int startMode) {
  Window* win = windowCreate(inst, I, 1280, 720);
  enum Phase { Test, Results, Free } phase = (startMode >= 0 && startMode <= 2) ? Free : Test;
  // Three tests in a fixed order.
  static const int kOrder[3] = {0, 1, 2};
  int idx = 0;
  double sumMs[3] = {}, sumLat[3] = {};
  size_t cnt[3] = {};
  int cur = phase == Free ? startMode : kOrder[0];
  HudData res;  // measurements of the guided test
  const double warm = std::min(3.0, dwell * 0.3);
  auto resetTest = [&] {
    idx = 0;
    std::fill(sumMs, sumMs + 3, 0.0);
    std::fill(sumLat, sumLat + 3, 0.0);
    std::fill(cnt, cnt + 3, size_t(0));
    res = HudData{};
  };
  int rc = 0;
  while (!windowClosed(win)) {
    Config cfg = base;
    // the result screen keeps the pipelined scene running behind the card
    if (phase == Results) cur = 2;
    cfg.mode = kModes[cur].mode;
    cfg.inflight = kModes[cur].inflight;
    cfg.extWindow = win;
    cfg.window = true;
    cfg.demoScene = true;
    cfg.frames = 1u << 30;
    cfg.warmup = 20;
    // the very first step also pre-heats the GPUs, so every measured step starts from the same state
    const double stepWarm = (phase == Test && idx == 0) ? warm + 5.0 : warm;
    const double stepDwell = (phase == Test && idx == 0) ? dwell + 5.0 : dwell;
    int next = cur;
    Phase nextPhase = phase;
    std::deque<double> times;
    std::vector<double> sampleMs, sampleLat;
    uint64_t t0 = hostNowNs(), lastHud = 0;
    double latency = 0;
    auto sm = [](double& acc, double v) { acc = acc == 0 ? v : acc * 0.92 + v * 0.08; };
    cfg.onFrame = [&](const FrameStats& s) {
      times.push_back(s.frameTime);
      if (times.size() > 440) times.pop_front();
      sm(latency, s.latency);
      uint64_t now = hostNowNs();
      double elapsed = double(now - t0) * 1e-9;
      if (phase == Test && elapsed > stepWarm) {
        sampleMs.push_back(s.frameTime);
        sampleLat.push_back(s.latency);
      }
      if (now - lastHud > (phase == Results ? 500'000'000ull : 150'000'000ull)) {
        lastHud = now;
        size_t n = std::min<size_t>(times.size(), 90);
        double avg = 0;
        for (size_t i = times.size() - n; i < times.size(); i++) avg += times[i];
        avg = n ? avg / double(n) : 0;
        HudData h;
        if (phase == Results) {
          h = res;
          h.screen = 1;
        } else {
          h.mode = cur;
          h.title = kModes[cur].title;
          h.description = kModes[cur].what;
          h.caption = kModes[cur].caption;
          h.step = phase == Test ? idx + 1 : 0;
          h.stepCount = 3;
          h.stepTotal = stepDwell;
          h.stepLeft = stepDwell - elapsed;
          h.fps = avg > 0 ? 1000.0 / avg : 0;
          h.frameMs = avg;
          h.latencyMs = latency;
          h.renderW = uint32_t(base.outW / base.scale + 0.5);
          h.renderH = uint32_t(base.outH / base.scale + 0.5);
          h.outW = base.outW;
          h.outH = base.outH;
        }
        windowSetHud(win, h);
      }
      int k = windowTakeKey(win);
      if (k == 27) return false;
      if (k == 'r' || (k == ' ' && phase != Results)) {
        nextPhase = Test;
        resetTest();
        next = kOrder[0];
        return false;
      }
      if (k == '1' || k == '2' || k == '3') {
        nextPhase = Free;
        next = k - '1';
        return false;
      }
      if (phase == Test && elapsed > stepDwell && !sampleMs.empty()) {
        sumMs[cur] += std::accumulate(sampleMs.begin(), sampleMs.end(), 0.0);
        sumLat[cur] += std::accumulate(sampleLat.begin(), sampleLat.end(), 0.0);
        cnt[cur] += sampleMs.size();
        if (++idx == 3) {
          for (int m = 0; m < 3; m++) {
            res.modeMs[m] = sumMs[m] / double(cnt[m]);
            res.modeFps[m] = 1000.0 / res.modeMs[m];
            res.modeLat[m] = sumLat[m] / double(cnt[m]);
          }
          describe(res);
          nextPhase = Results;
        } else {
          next = kOrder[idx];
        }
        return false;
      }
      return true;
    };
    try {
      runExperiment(inst, D, I, cfg);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "demo error: %s\n", e.what());
      rc = 1;
      break;
    }
    cur = next;
    phase = nextPhase;
  }
  windowDestroy(win, I);
  return rc;
}
