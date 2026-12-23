// On-screen display for the live demo, drawn on the CPU into an RGBA buffer.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct HudData {
  int screen = 0;  // 0 live view, 1 result screen
  // live view
  int mode = 0;  // 0 D-GPU only, 1 synchronous offload, 2 pipelined offload
  std::string title, description, caption;
  int stepCount = 3;
  int step = 0;  // 1..3 while the automatic test runs, 0 = free play
  double stepLeft = 0, stepTotal = 0;
  double fps = 0, frameMs = 0, latencyMs = 0;
  uint32_t renderW = 0, renderH = 0, outW = 0, outH = 0;
  double dLoad = 0, iLoad = 0;  // busy fraction of the frame interval, 0..1
  std::string dName, iName;
  std::vector<float> graph;  // frame times in ms, oldest first
  // result screen
  double modeFps[3] = {0, 0, 0}, modeMs[3] = {0, 0, 0}, modeLat[3] = {0, 0, 0};
  int best = 0;
  std::string verdict, verdictSub;

};

// Panel sizes in logical units; the caller scales by `ui`.
constexpr int kHudW = 540, kHudH = 326, kResW = 640, kResH = 424;
void hudSize(const HudData& d, int& w, int& h);
// Renders into `px` (stride = pxW pixels). Returns false if the buffer is too small.
bool hudRender(const HudData& d, uint32_t* px, uint32_t pxW, uint32_t pxH, float ui, bool bgra);
