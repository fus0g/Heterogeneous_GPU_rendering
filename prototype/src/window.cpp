#include "window.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "hud.hpp"

#ifdef HAVE_GLFW
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

struct Window {
  GLFWwindow* win = nullptr;
  VkInstance inst = VK_NULL_HANDLE;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  VkSwapchainKHR chain = VK_NULL_HANDLE;
  VkExtent2D extent{};
  std::vector<VkImage> images;
  std::vector<VkSemaphore> done;
  VkSemaphore acquired = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  // on-screen display
  static constexpr uint32_t MAXW = 1700, MAXH = 1300;  // room for a UI scale of 2.5
  uint32_t hudW = 0, hudH = 0;
  int32_t hudX = 16, hudY = 16;
  Buffer hudBuf;
  bool hudOn = false, bgra = true, closed = false;
  int pendingKey = 0;
  bool prevKey[5] = {};
};

bool windowSupported() { return true; }

std::vector<const char*> windowInstanceExtensions() {
  if (!glfwInit()) throw std::runtime_error("glfwInit failed (no display?)");
  uint32_t n = 0;
  const char** e = glfwGetRequiredInstanceExtensions(&n);
  if (!e) throw std::runtime_error("GLFW found no Vulkan surface extensions");
  return {e, e + n};
}

static void buildSwapchain(Window* w, const Gpu& g) {
  vkDeviceWaitIdle(g.dev);
  VkSurfaceCapabilitiesKHR caps;
  VK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(g.phys, w->surface, &caps));
  int fw = 0, fh = 0;
  glfwGetFramebufferSize(w->win, &fw, &fh);
  w->extent = caps.currentExtent.width != UINT32_MAX
                  ? caps.currentExtent
                  : VkExtent2D{uint32_t(std::max(fw, 1)), uint32_t(std::max(fh, 1))};
  uint32_t n = 0;
  vkGetPhysicalDeviceSurfacePresentModesKHR(g.phys, w->surface, &n, nullptr);
  std::vector<VkPresentModeKHR> modes(n);
  vkGetPhysicalDeviceSurfacePresentModesKHR(g.phys, w->surface, &n, modes.data());
  VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
  for (auto m : modes)
    if (m == VK_PRESENT_MODE_MAILBOX_KHR) mode = m;
  vkGetPhysicalDeviceSurfaceFormatsKHR(g.phys, w->surface, &n, nullptr);
  std::vector<VkSurfaceFormatKHR> formats(n);
  vkGetPhysicalDeviceSurfaceFormatsKHR(g.phys, w->surface, &n, formats.data());
  VkSurfaceFormatKHR fmt = formats.at(0);
  for (auto f : formats)  // frames are already gamma encoded: want UNORM
    if (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) {
      fmt = f;
      break;
    }

  w->bgra = fmt.format != VK_FORMAT_R8G8B8A8_UNORM && fmt.format != VK_FORMAT_R8G8B8A8_SRGB;
  VkSwapchainKHR old = w->chain;
  VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  ci.surface = w->surface;
  ci.minImageCount = caps.minImageCount + 1;
  if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
  ci.imageFormat = fmt.format;
  ci.imageColorSpace = fmt.colorSpace;
  ci.imageExtent = w->extent;
  ci.imageArrayLayers = 1;
  ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ci.preTransform = caps.currentTransform;
  ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  ci.presentMode = mode;
  ci.clipped = VK_TRUE;
  ci.oldSwapchain = old;
  VK(vkCreateSwapchainKHR(g.dev, &ci, nullptr, &w->chain));
  if (old) vkDestroySwapchainKHR(g.dev, old, nullptr);
  vkGetSwapchainImagesKHR(g.dev, w->chain, &n, nullptr);
  w->images.resize(n);
  vkGetSwapchainImagesKHR(g.dev, w->chain, &n, w->images.data());
  VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  while (w->done.size() < n) {
    VkSemaphore s;
    VK(vkCreateSemaphore(g.dev, &si, nullptr, &s));
    w->done.push_back(s);
  }
}

Window* windowCreate(VkInstance inst, const Gpu& g, uint32_t width, uint32_t height) {
  auto* w = new Window;
  w->inst = inst;
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  w->win = glfwCreateWindow(int(width), int(height), "hybrid_upscale", nullptr, nullptr);
  if (!w->win) throw std::runtime_error("cannot create window");
  VK(glfwCreateWindowSurface(inst, w->win, nullptr, &w->surface));
  VkBool32 ok = VK_FALSE;
  vkGetPhysicalDeviceSurfaceSupportKHR(g.phys, g.family, w->surface, &ok);
  if (!ok) throw std::runtime_error("I-GPU queue cannot present to this surface");
  VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  VK(vkCreateSemaphore(g.dev, &si, nullptr, &w->acquired));
  w->fence = createFence(g);
  w->cmd = allocCmd(g);
  w->hudBuf = createBuffer(g, VkDeviceSize(Window::MAXW) * Window::MAXH * 4,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  std::memset(w->hudBuf.map, 0, w->hudBuf.size);
  buildSwapchain(w, g);
  return w;
}

static void layout(VkCommandBuffer c, VkImage img, VkImageLayout from, VkImageLayout to) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.oldLayout = from;
  b.newLayout = to;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &b);
}

bool windowPresent(Window* w, const Gpu& g, const Image& img) {
  glfwPollEvents();
  {
    const int keys[5] = {GLFW_KEY_1, GLFW_KEY_2, GLFW_KEY_3, GLFW_KEY_SPACE, GLFW_KEY_R};
    const int codes[5] = {'1', '2', '3', ' ', 'r'};
    for (int k = 0; k < 5; k++) {
      bool down = glfwGetKey(w->win, keys[k]) == GLFW_PRESS;
      if (down && !w->prevKey[k]) w->pendingKey = codes[k];
      w->prevKey[k] = down;
    }
  }
  if (glfwWindowShouldClose(w->win) || glfwGetKey(w->win, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
    w->closed = true;
    w->pendingKey = 27;
    return false;
  }
  uint32_t idx = 0;
  VkResult r = vkAcquireNextImageKHR(g.dev, w->chain, 1'000'000'000ull, w->acquired,
                                     VK_NULL_HANDLE, &idx);
  if (r == VK_ERROR_OUT_OF_DATE_KHR) {
    buildSwapchain(w, g);
    return true;
  }
  if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return true;
  beginCmd(w->cmd);
  layout(w->cmd, w->images[idx], VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  VkImageBlit blit{};
  blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.dstSubresource = blit.srcSubresource;
  blit.srcOffsets[1] = {int32_t(img.w), int32_t(img.h), 1};
  blit.dstOffsets[1] = {int32_t(w->extent.width), int32_t(w->extent.height), 1};
  vkCmdBlitImage(w->cmd, img.img, VK_IMAGE_LAYOUT_GENERAL, w->images[idx],
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
  if (w->hudOn && w->hudW && w->extent.width > 64 && w->extent.height > 64) {
    layout(w->cmd, w->images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy bc{};
    bc.bufferRowLength = Window::MAXW;
    bc.bufferImageHeight = Window::MAXH;
    bc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bc.imageOffset = {w->hudX, w->hudY, 0};
    bc.imageExtent = {std::min(w->hudW, w->extent.width - uint32_t(w->hudX)),
                      std::min(w->hudH, w->extent.height - uint32_t(w->hudY)), 1};
    vkCmdCopyBufferToImage(w->cmd, w->hudBuf.buf, w->images[idx],
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bc);
  }
  layout(w->cmd, w->images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
  VK(vkEndCommandBuffer(w->cmd));
  VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.waitSemaphoreCount = 1;
  si.pWaitSemaphores = &w->acquired;
  si.pWaitDstStageMask = &stage;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &w->cmd;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &w->done[idx];
  VK(vkQueueSubmit(g.queue, 1, &si, w->fence));
  waitFence(g, w->fence);
  VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
  pi.waitSemaphoreCount = 1;
  pi.pWaitSemaphores = &w->done[idx];
  pi.swapchainCount = 1;
  pi.pSwapchains = &w->chain;
  pi.pImageIndices = &idx;
  r = vkQueuePresentKHR(g.queue, &pi);
  if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) buildSwapchain(w, g);
  return true;
}

void windowSetHud(Window* w, const HudData& hud) {
  int lw, lh;
  hudSize(hud, lw, lh);
  // largest scale at which the panel still fits the window, capped at 2.5x
  float ui = std::min({float(w->extent.height) / (float(lh) + 40.f), float(w->extent.width) / (float(lw) + 40.f), 2.5f});
  ui = std::max(ui, 0.6f);
  w->hudW = uint32_t(std::ceil(lw * ui));
  w->hudH = uint32_t(std::ceil(lh * ui));
  if (hud.screen == 1) {  // result screen: centred
    w->hudX = int32_t(w->extent.width > w->hudW ? (w->extent.width - w->hudW) / 2 : 0);
    w->hudY = int32_t(w->extent.height > w->hudH ? (w->extent.height - w->hudH) / 2 : 0);
  } else {
    w->hudX = w->hudY = int32_t(16.f * std::max(ui, 1.f));
  }
  w->hudOn = hudRender(hud, static_cast<uint32_t*>(w->hudBuf.map), Window::MAXW, Window::MAXH, ui, w->bgra);
}

void windowClearHud(Window* w) { w->hudOn = false; }

int windowTakeKey(Window* w) {
  int k = w->pendingKey;
  w->pendingKey = 0;
  return k;
}
bool windowClosed(Window* w) { return w->closed; }

void windowTitle(Window* w, const std::string& t) { glfwSetWindowTitle(w->win, t.c_str()); }

void windowDestroy(Window* w, const Gpu& g) {
  if (!w) return;
  vkDeviceWaitIdle(g.dev);
  for (auto s : w->done) vkDestroySemaphore(g.dev, s, nullptr);
  w->hudBuf.destroy(g);
  vkDestroySemaphore(g.dev, w->acquired, nullptr);
  vkDestroyFence(g.dev, w->fence, nullptr);
  vkDestroySwapchainKHR(g.dev, w->chain, nullptr);
  vkDestroySurfaceKHR(w->inst, w->surface, nullptr);
  glfwDestroyWindow(w->win);
  glfwTerminate();
  delete w;
}

#else
struct Window {};
bool windowSupported() { return false; }
std::vector<const char*> windowInstanceExtensions() { return {}; }
Window* windowCreate(VkInstance, const Gpu&, uint32_t, uint32_t) { return nullptr; }
bool windowPresent(Window*, const Gpu&, const Image&) { return false; }
void windowTitle(Window*, const std::string&) {}
void windowSetHud(Window*, const HudData&) {}
void windowClearHud(Window*) {}
int windowTakeKey(Window*) { return 0; }
bool windowClosed(Window*) { return true; }
void windowDestroy(Window*, const Gpu&) {}
#endif
