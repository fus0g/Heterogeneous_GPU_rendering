// Optional live view, presented by the I-GPU (which drives a laptop panel).
#pragma once
#include <string>
#include <vector>

#include "vk.hpp"

struct Window;
bool windowSupported();
std::vector<const char*> windowInstanceExtensions();
Window* windowCreate(VkInstance inst, const Gpu& g, uint32_t w, uint32_t h);
// Blits an image in GENERAL layout to the window. Returns false once closed.
bool windowPresent(Window* w, const Gpu& g, const Image& img);
void windowTitle(Window* w, const std::string& title);
void windowDestroy(Window* w, const Gpu& g);

// ---- on-screen display (demo) ----
struct HudData;
void windowSetHud(Window* w, const HudData& hud);  // rendered on the CPU, copied on top of each frame
// Returns the last key pressed since the previous call ('1','2','3',' ','r', 27 = Esc), or 0.
void windowClearHud(Window* w);  // remove the overlay
int windowTakeKey(Window* w);
bool windowClosed(Window* w);
