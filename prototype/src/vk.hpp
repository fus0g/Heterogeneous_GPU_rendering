// Minimal Vulkan helpers. One Gpu = one VkInstance-shared physical device with
// its own VkDevice and a single graphics+compute queue.
#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define VK(call)                                                             \
  do {                                                                       \
    VkResult vk_r_ = (call);                                                 \
    if (vk_r_ != VK_SUCCESS)                                                 \
      throw std::runtime_error(std::string(#call) + " failed: " +            \
                               std::to_string(vk_r_));                       \
  } while (0)

uint64_t hostNowNs();  // CLOCK_MONOTONIC

VkInstance createInstance(bool validation, const std::vector<const char*>& extra);
int validationErrorCount();
void destroyInstance(VkInstance inst);

struct Gpu {
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceDriverProperties driver{};
  VkPhysicalDeviceMemoryProperties mem{};
  bool hasHostPtr = false, hasDmaBuf = false, hasCalibrated = false, hasForeignQueue = false, hasFp16 = false;
  VkDeviceSize hostPtrAlign = 4096;
  uint32_t tsValidBits = 64;
  // calibration pair: device ticks <-> host ns
  uint64_t calDev = 0, calHost = 0;

  PFN_vkGetMemoryHostPointerPropertiesEXT getHostPtrProps = nullptr;
  PFN_vkGetMemoryFdKHR getMemoryFd = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR getMemoryFdProps = nullptr;
  PFN_vkGetCalibratedTimestampsKHR getCalibrated = nullptr;

  void init(VkPhysicalDevice pd, bool wantSwapchain);
  void destroy();
  void calibrate();
  uint64_t toHostNs(uint64_t ticks) const;
  double ticksToMs(uint64_t a, uint64_t b) const;
  uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags need,
                      VkMemoryPropertyFlags prefer = 0) const;
};

struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* map = nullptr;
  void destroy(const Gpu& g);
};

struct Image {
  VkImage img = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  uint32_t w = 0, h = 0;
  void destroy(const Gpu& g);
};

Buffer createBuffer(const Gpu& g, VkDeviceSize size, VkMemoryPropertyFlags need,
                    VkMemoryPropertyFlags prefer = 0);
Image createImage(const Gpu& g, uint32_t w, uint32_t h);

// ---- cross-device sharing -------------------------------------------------
enum class Transfer { Staging, HostPtr, DmaBuf };
const char* transferName(Transfer t);

// A pair of buffers (one per device) that carry one frame across.
//  Staging: two separate host-visible buffers, CPU memcpy in between.
//  HostPtr: one page-aligned host allocation imported into both devices.
//  DmaBuf : memory exported by one device and imported by the other.
struct CrossBuffer {
  Buffer src, dst;
  void* hostAlloc = nullptr;
  Transfer kind = Transfer::Staging;
  void destroy(const Gpu& a, const Gpu& b);
};
// Throws if the strategy is not supported by this driver pair.
CrossBuffer createCrossBuffer(const Gpu& a, const Gpu& b, VkDeviceSize size,
                              Transfer kind, bool exportFromDst = true);

// ---- commands -------------------------------------------------------------
VkCommandBuffer allocCmd(const Gpu& g);
VkFence createFence(const Gpu& g);
void beginCmd(VkCommandBuffer c);
void submitCmd(const Gpu& g, VkCommandBuffer c, VkFence f);
void waitFence(const Gpu& g, VkFence f);  // waits and resets
void fullBarrier(VkCommandBuffer c);
// Queue-family ownership transfer for memory shared with the other device:
// release on the writer after its last write, acquire on the reader before its
// first read. HostPtr uses VK_QUEUE_FAMILY_EXTERNAL, dma-buf FOREIGN. Without
// `ownership` it degrades to an ordinary barrier (the earlier behaviour).
void crossBarrier(VkCommandBuffer c, const Gpu& g, VkBuffer b, Transfer kind, bool release,
                  bool ownership = true);
void hostBarrier(VkCommandBuffer c);
void toGeneral(VkCommandBuffer c, VkImage img);
void copyImageToBuffer(VkCommandBuffer c, const Image& i, VkBuffer b);
void copyBufferToImage(VkCommandBuffer c, VkBuffer b, const Image& i);
