#include "hud.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <map>
#include <tuple>

#define STB_TRUETYPE_IMPLEMENTATION
#include "hud_ttf.hpp"
#include "stb_truetype.h"

namespace {
// Fonts are rasterised at the exact device size on demand, so text stays crisp at any UI scale.
struct HudFont {
  int face;
  float px;  // em size in logical units
};
const HudFont fReg12{0, 12.5f}, fLbl11{1, 10.5f}, fSem13{1, 13.f}, fTitle17{1, 17.f}, fVal20{1, 20.f}, fBig52{2, 52.f};

stbtt_fontinfo* face(int i) {
  static stbtt_fontinfo info[3];
  static bool ready = false;
  if (!ready) {
    const unsigned char* data[3] = {kInterRegular, kInterSemiBold, kInterBold};
    for (int k = 0; k < 3; k++) stbtt_InitFont(&info[k], data[k], 0);
    ready = true;
  }
  return &info[i];
}

struct Bitmap {
  std::vector<uint8_t> a;
  int w = 0, h = 0, xo = 0, yo = 0;
};

struct Canvas {
  uint32_t* px;
  uint32_t w, h;
  float ui;
  bool bgra;

  // colours are 0xRRGGBB
  uint32_t pack(uint32_t rgb) const {
    uint32_t r = rgb >> 16 & 255, g = rgb >> 8 & 255, b = rgb & 255;
    return bgra ? (0xffu << 24 | r << 16 | g << 8 | b) : (0xffu << 24 | b << 16 | g << 8 | r);
  }
  void blend(int x, int y, uint32_t rgb, float a) {
    if (x < 0 || y < 0 || x >= int(w) || y >= int(h) || a <= 0) return;
    uint32_t& p = px[size_t(y) * w + x];
    uint32_t r = rgb >> 16 & 255, g = rgb >> 8 & 255, b = rgb & 255;
    uint32_t pr = bgra ? (p >> 16 & 255) : (p & 255), pg = p >> 8 & 255, pb = bgra ? (p & 255) : (p >> 16 & 255);
    a = std::min(a, 1.f);
    auto mix = [&](uint32_t s, uint32_t d) { return uint32_t(float(d) + (float(s) - float(d)) * a + 0.5f); };
    p = pack(mix(r, pr) << 16 | mix(g, pg) << 8 | mix(b, pb));
  }
  // rectangle in logical units
  void rect(float x, float y, float rw, float rh, uint32_t rgb, float a = 1.f) {
    int x0 = int(std::lround(x * ui)), y0 = int(std::lround(y * ui));
    int x1 = int(std::lround((x + rw) * ui)), y1 = int(std::lround((y + rh) * ui));
    for (int j = y0; j < y1; j++)
      for (int i = x0; i < x1; i++) blend(i, j, rgb, a);
  }
  // rectangle with rounded ends (anti-aliased), logical units
  void pill(float x, float y, float rw, float rh, uint32_t rgb, float a = 1.f) {
    float r = rh * 0.5f * ui, X = x * ui, Y = y * ui, W = rw * ui, H = rh * ui;
    if (W < 2 * r) r = W * 0.5f;
    for (int j = int(Y) - 1; j <= int(Y + H) + 1; j++)
      for (int i = int(X) - 1; i <= int(X + W) + 1; i++) {
        // (not std::clamp: for a circle W == 2r and rounding can make hi < lo)
        float cx = std::max(X + r, std::min(float(i) + 0.5f, X + W - r)), cy = std::max(Y + r, std::min(float(j) + 0.5f, Y + H - r));
        float d = std::hypot(float(i) + 0.5f - cx, float(j) + 0.5f - cy) - r;
        blend(i, j, rgb, a * std::clamp(0.5f - d, 0.f, 1.f));
      }
  }
  static uint32_t next(const std::string& s, size_t& i) {
    unsigned char c = s[i++];
    if (c < 0x80) return c;
    int n = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : 1;
    uint32_t cp = c & (0x3f >> n);
    while (n-- && i < s.size()) cp = cp << 6 | (s[i++] & 0x3f);
    return cp;
  }
  static uint32_t known(const HudFont& f, uint32_t cp) { return stbtt_FindGlyphIndex(face(f.face), int(cp)) ? cp : '?'; }
  // advance in logical units; digits share the width of '0' so numbers do not jitter
  static float advance(const HudFont& f, uint32_t cp) {
    stbtt_fontinfo* fi = face(f.face);
    int adv, lsb;
    stbtt_GetCodepointHMetrics(fi, int(cp >= '0' && cp <= '9' ? '0' : cp), &adv, &lsb);
    return float(adv) * stbtt_ScaleForMappingEmToPixels(fi, f.px);
  }
  float width(const HudFont& f, const std::string& s, float track = 0) const {
    float wsum = 0;
    for (size_t i = 0; i < s.size();) wsum += advance(f, known(f, next(s, i))) + track;
    return wsum;
  }
  const Bitmap& glyph(const HudFont& f, uint32_t cp) {
    static std::map<std::tuple<int, uint32_t, int>, Bitmap> cache;
    auto key = std::make_tuple(f.face, cp, int(std::lround(f.px * ui * 100)));
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    stbtt_fontinfo* fi = face(f.face);
    float sc = stbtt_ScaleForMappingEmToPixels(fi, f.px * ui);
    Bitmap b;
    unsigned char* bm = stbtt_GetCodepointBitmap(fi, sc, sc, int(cp), &b.w, &b.h, &b.xo, &b.yo);
    if (bm) {
      b.a.assign(bm, bm + size_t(b.w) * size_t(b.h));
      stbtt_FreeBitmap(bm, nullptr);
    }
    return cache.emplace(key, std::move(b)).first->second;
  }
  // (x, y) = left end of the baseline, logical units; align: 0 left, 1 right, 2 centre
  void text(const HudFont& f, float x, float y, const std::string& s, uint32_t rgb, float track = 0,
            int align = 0, float alpha = 1.f) {
    if (align) x -= width(f, s, track) * (align == 1 ? 1.f : 0.5f);
    float pen = x;
    int by = int(std::lround(y * ui));
    for (size_t i = 0; i < s.size();) {
      uint32_t cp = known(f, next(s, i));
      const Bitmap& g = glyph(f, cp);
      int bx = int(std::lround(pen * ui));
      for (int j = 0; j < g.h; j++)
        for (int ii = 0; ii < g.w; ii++) {
          uint8_t v = g.a[size_t(j) * size_t(g.w) + size_t(ii)];
          if (v) blend(bx + g.xo + ii, by + g.yo + j, rgb, float(v) / 255.f * alpha);
        }
      pen += advance(f, cp) + track;
    }
  }
};

std::string num(const char* fmtStr, double v) {
  char b[48];
  std::snprintf(b, sizeof b, fmtStr, v);
  return b;
}

const uint32_t kBg = 0x0d1117, kBorder = 0x263241, kText = 0xe6edf3, kMuted = 0x8b98a8, kDim = 0x5b6878,
               kRule = 0x1f2a37, kTrack = 0x161d27;
const uint32_t kMode[3] = {0x257de0, 0xf47230, 0x00b894};  // same colours as the paper's figures
const uint32_t kDGpu = 0x5b8def, kIGpu = 0xb36bd6, kGood = 0x3fcf8e, kBad = 0xf0716a;
}  // namespace


namespace {
void frame(Canvas& c, int W, int H, uint32_t accent) {
  c.rect(0, 0, W, H, kBorder);
  c.rect(1.f / c.ui, 1.f / c.ui, W - 2.f / c.ui, H - 2.f / c.ui, kBg);
  c.rect(0, 0, W, 3, accent);
}

void keycaps(Canvas& c, float y, const char* const* keys, const char* const* what, int n, float x) {
  for (int i = 0; i < n; i++) {
    float kw = std::max(18.f, c.width(fSem13, keys[i]) + 12);
    c.pill(x, y, kw, 16, kTrack);
    c.text(fSem13, x + kw / 2, y + 12, keys[i], kText, 0, 2);
    c.text(fReg12, x + kw + 5, y + 12, what[i], kMuted);
    x += kw + 5 + c.width(fReg12, what[i]) + 14;
  }
}

// One labelled box of the "how the frame is made" strip.
void stageBox(Canvas& c, float x, float y, float w, const char* what, const char* who, uint32_t col) {
  c.pill(x, y, w, 40, kTrack);
  c.rect(x + 12, y + 10, 3, 20, col);
  c.text(fSem13, x + 24, y + 17, what, kText);
  c.text(fReg12, x + 24, y + 33, who, col);
}

void arrow(Canvas& c, float x, float y) { c.text(fSem13, x, y, "→", kDim, 0, 2); }

void liveCard(const HudData& d, Canvas& c) {
  const uint32_t modeCol = kMode[std::clamp(d.mode, 0, 2)];
  const float PAD = 20, IW = kHudW - 2 * PAD;
  frame(c, kHudW, kHudH, modeCol);

  c.text(fLbl11, PAD, 27, "HYBRID GPU UPSCALING", kMuted, 1.4f);
  c.text(fLbl11, kHudW - PAD, 27, d.step ? "TEST  " + std::to_string(d.step) + " OF " + std::to_string(d.stepCount) : "FREE PLAY", kDim, 1.2f, 1);
  c.rect(PAD, 38, IW, 1, kRule);
  if (d.step && d.stepTotal > 0)
    c.rect(PAD, 38, IW * std::clamp(float(1.0 - d.stepLeft / d.stepTotal), 0.f, 1.f), 2, modeCol);

  c.pill(PAD, 50, 28, 28, modeCol);
  c.text(fTitle17, PAD + 14, 70, std::to_string(d.mode + 1), 0xffffff, 0, 2);
  c.text(fTitle17, PAD + 40, 64, d.title, kText);
  c.text(fReg12, PAD + 40, 82, d.description, kMuted);

  // the one number that matters
  c.text(fBig52, PAD - 2, 150, d.fps > 0 ? num("%.0f", d.fps) : "—", kText);
  c.text(fLbl11, PAD, 168, "FRAMES PER SECOND", kMuted, 1.1f);
  c.text(fLbl11, 210, 112, "TIME PER FRAME", kMuted, 1.1f);
  c.text(fVal20, 210, 138, d.frameMs > 0 ? num("%.1f", d.frameMs) : "—", kText);
  c.text(fReg12, 210 + c.width(fVal20, d.frameMs > 0 ? num("%.1f", d.frameMs) : "—") + 4, 138, "ms", kDim);
  c.text(fLbl11, 370, 112, "DELAY", kMuted, 1.1f);
  c.text(fVal20, 370, 138, d.latencyMs > 0 ? num("%.0f", d.latencyMs) : "—", kText);
  c.text(fReg12, 370 + c.width(fVal20, d.latencyMs > 0 ? num("%.0f", d.latencyMs) : "—") + 4, 138, "ms", kDim);
  c.text(fReg12, 210, 163, "Drawn at " + num("%.0f", d.renderW) + "×" + num("%.0f", d.renderH) + ", enlarged to " +
                               num("%.0f", d.outW) + "×" + num("%.0f", d.outH), kMuted);

  // how each frame is made
  c.rect(PAD, 182, IW, 1, kRule);
  c.text(fLbl11, PAD, 201, "HOW EACH FRAME IS MADE", kMuted, 1.4f);
  const bool upI = d.mode != 0;
  const float bw = 148, gap = 28;
  stageBox(c, PAD, 212, bw, "1  Draw the scene", "Discrete GPU", kDGpu);
  arrow(c, PAD + bw + gap / 2, 238);
  stageBox(c, PAD + bw + gap, 212, bw, "2  Enlarge & sharpen", upI ? "Integrated GPU" : "Discrete GPU", upI ? kIGpu : kDGpu);
  arrow(c, PAD + 2 * (bw + gap) - gap / 2, 238);
  stageBox(c, PAD + 2 * (bw + gap), 212, bw, "3  Show on screen", "Integrated GPU", kIGpu);
  c.text(fReg12, PAD, 276, d.caption, kText);

  const char* keys[2] = {"R", "Esc"};
  const char* what[2] = {"Restart test", "Quit"};
  keycaps(c, 296, keys, what, 2, PAD);
}

void resultsCard(const HudData& d, Canvas& c) {
  const float W = kResW, H = kResH, PAD = 24, IW = W - 2 * PAD;
  const uint32_t accent = kMode[std::clamp(d.best, 0, 2)];
  frame(c, int(W), int(H), accent);

  c.text(fLbl11, PAD, 29, "TEST COMPLETE", kMuted, 1.6f);
  c.text(fReg12, W - PAD, 29, "AMD FSR upscaling, same scene in every test", kDim, 0, 1);
  c.rect(PAD, 40, IW, 1, kRule);

  // verdict
  c.text(fTitle17, PAD, 74, d.verdict, kText);
  c.text(fReg12, PAD, 96, d.verdictSub, kMuted);

  // the three results
  const char* names[3] = {"D-GPU only", "Synchronous offload", "Pipelined offload"};
  const char* about[3] = {"The discrete GPU does all the work.",
                          "Integrated GPU upscales, but the GPUs take turns.",
                          "Integrated GPU upscales while the discrete GPU draws the next frame."};
  double maxFps = 1;
  for (double v : d.modeFps) maxFps = std::max(maxFps, v);
  for (int i = 0; i < 3; i++) {
    float y = 122 + float(i) * 84;
    bool win = i == d.best;
    c.rect(PAD, y - 4, IW, 78, win ? 0x111a24 : kBg);
    c.rect(PAD, y - 4, 3, 78, kMode[i], win ? 1.f : 0.6f);
    c.text(fSem13, PAD + 14, y + 14, names[i], kText);
    if (win) {
      c.pill(PAD + 14 + c.width(fSem13, names[i]) + 10, y + 3, 62, 15, kMode[i]);
      c.text(fLbl11, PAD + 14 + c.width(fSem13, names[i]) + 41, y + 14, "FASTEST", 0x0d1117, 0.8f, 2);
    }
    c.text(fReg12, PAD + 14, y + 33, about[i], kMuted);
    c.pill(PAD + 14, y + 42, 440, 10, kTrack);
    if (d.modeFps[i] > 0) c.pill(PAD + 14, y + 44, std::max(10.f, float(d.modeFps[i] / maxFps) * 440), 10, kMode[i], win ? 1.f : 0.65f);
    c.text(fVal20, W - PAD - 6, y + 22, d.modeFps[i] > 0 ? num("%.0f", d.modeFps[i]) : "—", kText, 0, 1);
    c.text(fReg12, W - PAD - 6, y + 40, "frames/second", kDim, 0, 1);
    if (d.modeFps[i] > 0)
      c.text(fReg12, PAD + 14, y + 67, num("%.1f", d.modeMs[i]) + " ms per frame   ·   " + num("%.0f", d.modeLat[i]) + " ms delay", kDim);
  }

  const char* keys[4] = {"R", "1", "2", "3"};
  const char* what[4] = {"Run again", "D-GPU only", "Sync", "Pipelined"};
  keycaps(c, H - 30, keys, what, 4, PAD);
  const char* k2[1] = {"Esc"};
  const char* w2[1] = {"Quit"};
  keycaps(c, H - 30, k2, w2, 1, W - PAD - 56);
}
}  // namespace

void hudSize(const HudData& d, int& w, int& h) {
  w = d.screen == 1 ? kResW : kHudW;
  h = d.screen == 1 ? kResH : kHudH;
}

bool hudRender(const HudData& d, uint32_t* px, uint32_t pxW, uint32_t pxH, float ui, bool bgra) {
  int w, h;
  hudSize(d, w, h);
  if (pxW < uint32_t(std::ceil(w * ui)) || pxH < uint32_t(std::ceil(h * ui))) return false;
  Canvas c{px, pxW, pxH, ui, bgra};
  if (d.screen == 1) resultsCard(d, c);
  else liveCard(d, c);
  return true;
}
