#include "vk.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <time.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static std::atomic<int> g_validationErrors{0};
int validationErrorCount() { return g_validationErrors.load(); }

uint64_t hostNowNs() {
#ifdef _WIN32
  static const LARGE_INTEGER freq = [] {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return f;
  }();
  LARGE_INTEGER t;
  QueryPerformanceCounter(&t);
  // split to avoid overflow of ticks * 1e9
  uint64_t sec = uint64_t(t.QuadPart) / uint64_t(freq.QuadPart);
  uint64_t rem = uint64_t(t.QuadPart) % uint64_t(freq.QuadPart);
  return sec * 1000000000ull + rem * 1000000000ull / uint64_t(freq.QuadPart);
#else
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
#endif
}

static VkDebugUtilsMessengerEXT g_messenger = VK_NULL_HANDLE;

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCb(
    VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* d, void*) {
  if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) g_validationErrors++;
  std::fprintf(stderr, "[validation] %s\n", d->pMessage);
  return VK_FALSE;
}

VkInstance createInstance(bool validation, const std::vector<const char*>& extra) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "hybrid_upscale";
  app.apiVersion = VK_API_VERSION_1_2;
  std::vector<const char*> ext = extra, layers;
  VkDebugUtilsMessengerCreateInfoEXT dbg{
      VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
  dbg.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
  dbg.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
  dbg.pfnUserCallback = debugCb;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &app;
  if (validation) {
    layers.push_back("VK_LAYER_KHRONOS_validation");
    ext.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    ci.pNext = &dbg;
  }
  ci.enabledExtensionCount = uint32_t(ext.size());
  ci.ppEnabledExtensionNames = ext.data();
  ci.enabledLayerCount = uint32_t(layers.size());
  ci.ppEnabledLayerNames = layers.data();
  VkInstance inst;
  VK(vkCreateInstance(&ci, nullptr, &inst));
  if (validation) {
    auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(inst, "vkCreateDebugUtilsMessengerEXT"));
    if (create) create(inst, &dbg, nullptr, &g_messenger);
  }
  return inst;
}

void destroyInstance(VkInstance inst) {
  if (g_messenger) {
    auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(inst, "vkDestroyDebugUtilsMessengerEXT"));
    if (destroy) destroy(inst, g_messenger, nullptr);
    g_messenger = VK_NULL_HANDLE;
  }
  vkDestroyInstance(inst, nullptr);
}

void Gpu::init(VkPhysicalDevice pd, bool wantSwapchain) {
  phys = pd;
  driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &driver;
  driver.pNext = &hp;
  vkGetPhysicalDeviceProperties2(pd, &p2);
  props = p2.properties;
  driver.pNext = nullptr;
  vkGetPhysicalDeviceMemoryProperties(pd, &mem);

  uint32_t n = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> avail(n);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, avail.data());
  auto has = [&](const char* e) {
    return std::any_of(avail.begin(), avail.end(), [&](const auto& a) {
      return std::strcmp(a.extensionName, e) == 0;
    });
  };
  std::vector<const char*> en;
  auto want = [&](const char* e) {
    if (!has(e)) return false;
    en.push_back(e);
    return true;
  };
  hasHostPtr = want(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
  if (hasHostPtr) hostPtrAlign = hp.minImportedHostPointerAlignment;
#ifndef _WIN32
  bool fd = want(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
  hasDmaBuf = fd && want(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
#endif
  hasCalibrated = want(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
#ifndef _WIN32
  hasForeignQueue = want(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
#endif
  if (wantSwapchain) want(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

  vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
  std::vector<VkQueueFamilyProperties> fam(n);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, fam.data());
  const VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
  for (family = 0; family < n; family++)
    if ((fam[family].queueFlags & need) == need) break;
  if (family == n) throw std::runtime_error("no graphics+compute queue");
  tsValidBits = fam[family].timestampValidBits;
  if (!tsValidBits) throw std::runtime_error("queue has no timestamp support");

  VkPhysicalDeviceShaderFloat16Int8Features f16{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  VkPhysicalDeviceFeatures2 feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  feat.pNext = &f16;
  vkGetPhysicalDeviceFeatures2(pd, &feat);
  hasFp16 = f16.shaderFloat16 && feat.features.shaderInt16;

  VkPhysicalDeviceShaderFloat16Int8Features ef16{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  ef16.shaderFloat16 = hasFp16;
  VkPhysicalDeviceFeatures ef{};
  ef.shaderInt16 = hasFp16;
  ef.shaderImageGatherExtended = feat.features.shaderImageGatherExtended;

  float prio = 1.f;
  VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  q.queueFamilyIndex = family;
  q.queueCount = 1;
  q.pQueuePriorities = &prio;
  VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  ci.pNext = &ef16;
  ci.queueCreateInfoCount = 1;
  ci.pQueueCreateInfos = &q;
  ci.enabledExtensionCount = uint32_t(en.size());
  ci.ppEnabledExtensionNames = en.data();
  ci.pEnabledFeatures = &ef;
  VK(vkCreateDevice(pd, &ci, nullptr, &dev));
  vkGetDeviceQueue(dev, family, 0, &queue);

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = family;
  VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));

  auto load = [&](const char* name) { return vkGetDeviceProcAddr(dev, name); };
  if (hasHostPtr)
    getHostPtrProps = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        load("vkGetMemoryHostPointerPropertiesEXT"));
  if (hasDmaBuf) {
    getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(load("vkGetMemoryFdKHR"));
    getMemoryFdProps = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        load("vkGetMemoryFdPropertiesKHR"));
  }
  if (hasCalibrated)
    getCalibrated = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
        load("vkGetCalibratedTimestampsKHR"));
  calibrate();
}

void Gpu::destroy() {
  if (!dev) return;
  vkDestroyCommandPool(dev, pool, nullptr);
  vkDestroyDevice(dev, nullptr);
  dev = VK_NULL_HANDLE;
}

void Gpu::calibrate() {
  if (!getCalibrated) return;
  VkCalibratedTimestampInfoKHR info[2] = {
      {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr,
       VK_TIME_DOMAIN_DEVICE_KHR},
      {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr,
#ifdef _WIN32
       VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR}};
#else
       VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR}};
#endif
  uint64_t ts[2], dev_ = 0;
  if (getCalibrated(dev, 2, info, ts, &dev_) != VK_SUCCESS) {
    // host time domain not offered by this driver: run without cross-device clocks
    getCalibrated = nullptr;
    hasCalibrated = false;
    return;
  }
  calDev = ts[0];
  calHost = ts[1];
}

// Signed tick difference b - a, honouring the queue's timestamp width.
static int64_t tickDiff(uint64_t a, uint64_t b, uint32_t bits) {
  uint64_t d = b - a;
  if (bits < 64) {
    d &= (1ull << bits) - 1;
    if (d & (1ull << (bits - 1))) d |= ~((1ull << bits) - 1);
  }
  return int64_t(d);
}

uint64_t Gpu::toHostNs(uint64_t ticks) const {
  if (!getCalibrated) return 0;
  double ns = double(tickDiff(calDev, ticks, tsValidBits)) * props.limits.timestampPeriod;
  return uint64_t(int64_t(calHost) + int64_t(ns));
}

double Gpu::ticksToMs(uint64_t a, uint64_t b) const {
  return double(tickDiff(a, b, tsValidBits)) * props.limits.timestampPeriod * 1e-6;
}

uint32_t Gpu::memoryType(uint32_t bits, VkMemoryPropertyFlags need,
                         VkMemoryPropertyFlags prefer) const {
  for (VkMemoryPropertyFlags f : {need | prefer, need})
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & f) == f) return i;
  throw std::runtime_error("no suitable memory type");
}

static const VkBufferUsageFlags kBufUsage =
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

Buffer createBuffer(const Gpu& g, VkDeviceSize size, VkMemoryPropertyFlags need,
                    VkMemoryPropertyFlags prefer) {
  Buffer b;
  b.size = size;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size;
  ci.usage = kBufUsage;
  VK(vkCreateBuffer(g.dev, &ci, nullptr, &b.buf));
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g.dev, b.buf, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = g.memoryType(req.memoryTypeBits, need, prefer);
  VK(vkAllocateMemory(g.dev, &ai, nullptr, &b.mem));
  VK(vkBindBufferMemory(g.dev, b.buf, b.mem, 0));
  if (need & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
    VK(vkMapMemory(g.dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
  return b;
}

void Buffer::destroy(const Gpu& g) {
  if (buf) vkDestroyBuffer(g.dev, buf, nullptr);
  if (mem) vkFreeMemory(g.dev, mem, nullptr);
  *this = {};
}

Image createImage(const Gpu& g, uint32_t w, uint32_t h) {
  Image i;
  i.w = w;
  i.h = h;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = VK_FORMAT_R8G8B8A8_UNORM;
  ci.extent = {w, h, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  VK(vkCreateImage(g.dev, &ci, nullptr, &i.img));
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(g.dev, i.img, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex =
      g.memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VK(vkAllocateMemory(g.dev, &ai, nullptr, &i.mem));
  VK(vkBindImageMemory(g.dev, i.img, i.mem, 0));
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = i.img;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = ci.format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VK(vkCreateImageView(g.dev, &vi, nullptr, &i.view));
  return i;
}

void Image::destroy(const Gpu& g) {
  if (view) vkDestroyImageView(g.dev, view, nullptr);
  if (img) vkDestroyImage(g.dev, img, nullptr);
  if (mem) vkFreeMemory(g.dev, mem, nullptr);
  *this = {};
}

const char* transferName(Transfer t) {
  switch (t) {
    case Transfer::Staging: return "staging";
    case Transfer::HostPtr: return "hostptr";
    default: return "dmabuf";
  }
}

static VkBuffer externalBuffer(const Gpu& g, VkDeviceSize size,
                               VkExternalMemoryHandleTypeFlagBits type) {
  VkExternalMemoryBufferCreateInfo ext{
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = type;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.pNext = &ext;
  ci.size = size;
  ci.usage = kBufUsage;
  VkBuffer b;
  VK(vkCreateBuffer(g.dev, &ci, nullptr, &b));
  return b;
}

static void requireFeature(const Gpu& g, VkExternalMemoryHandleTypeFlagBits type,
                           VkExternalMemoryFeatureFlags feature, const char* what) {
  VkPhysicalDeviceExternalBufferInfo info{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
  info.usage = kBufUsage;
  info.handleType = type;
  VkExternalBufferProperties p{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
  vkGetPhysicalDeviceExternalBufferProperties(g.phys, &info, &p);
  if (!(p.externalMemoryProperties.externalMemoryFeatures & feature))
    throw std::runtime_error(std::string(g.props.deviceName) + " cannot " + what);
}

static Buffer importHostPtr(const Gpu& g, void* ptr, VkDeviceSize size) {
  const auto type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
  requireFeature(g, type, VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
                 "import host pointers");
  Buffer b;
  b.size = size;
  b.buf = externalBuffer(g, size, type);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g.dev, b.buf, &req);
  VkMemoryHostPointerPropertiesEXT hp{
      VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
  VK(g.getHostPtrProps(g.dev, type, ptr, &hp));
  VkImportMemoryHostPointerInfoEXT imp{
      VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
  imp.handleType = type;
  imp.pHostPointer = ptr;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &imp;
  ai.allocationSize = size;
  ai.memoryTypeIndex = g.memoryType(req.memoryTypeBits & hp.memoryTypeBits, 0,
                                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  VK(vkAllocateMemory(g.dev, &ai, nullptr, &b.mem));
  VK(vkBindBufferMemory(g.dev, b.buf, b.mem, 0));
  b.map = ptr;
  return b;
}

CrossBuffer createCrossBuffer(const Gpu& a, const Gpu& b, VkDeviceSize size,
                              Transfer kind, bool exportFromDst) {
  CrossBuffer c;
  c.kind = kind;
  if (kind == Transfer::Staging) {
    // Source is read by the CPU, so cached memory matters a lot.
    c.src = createBuffer(a, size,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    c.dst = createBuffer(b, size,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    return c;
  }
  if (kind == Transfer::HostPtr) {
    if (!a.hasHostPtr || !b.hasHostPtr)
      throw std::runtime_error("VK_EXT_external_memory_host missing");
    VkDeviceSize align = std::max(a.hostPtrAlign, b.hostPtrAlign);
    size = (size + align - 1) / align * align;
#ifdef _WIN32
    c.hostAlloc = _aligned_malloc(size, align);
#else
    c.hostAlloc = std::aligned_alloc(align, size);
#endif
    std::memset(c.hostAlloc, 0, size);
    c.src = importHostPtr(a, c.hostAlloc, size);
    c.dst = importHostPtr(b, c.hostAlloc, size);
    return c;
  }
  // DMA-BUF
  if (!a.hasDmaBuf || !b.hasDmaBuf)
    throw std::runtime_error("VK_EXT_external_memory_dma_buf missing");
  const Gpu& ex = exportFromDst ? b : a;
  const Gpu& im = exportFromDst ? a : b;
  const auto type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  requireFeature(ex, type, VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT, "export dma-buf");
  requireFeature(im, type, VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT, "import dma-buf");

  Buffer e;
  e.size = size;
  e.buf = externalBuffer(ex, size, type);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(ex.dev, e.buf, &req);
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.buffer = e.buf;
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.pNext = &ded;
  exp.handleTypes = type;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &exp;
  ai.allocationSize = req.size;
  ai.memoryTypeIndex =
      ex.memoryType(req.memoryTypeBits, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  VK(vkAllocateMemory(ex.dev, &ai, nullptr, &e.mem));
  VK(vkBindBufferMemory(ex.dev, e.buf, e.mem, 0));
  VkMemoryGetFdInfoKHR gfd{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gfd.memory = e.mem;
  gfd.handleType = type;
  int fd = -1;
  VK(ex.getMemoryFd(ex.dev, &gfd, &fd));

  Buffer i;
  i.size = size;
  i.buf = externalBuffer(im, size, type);
  try {
    VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    VK(im.getMemoryFdProps(im.dev, type, fd, &fp));
    vkGetBufferMemoryRequirements(im.dev, i.buf, &req);
    VkMemoryDedicatedAllocateInfo ded2{
        VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded2.buffer = i.buf;
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    imp.pNext = &ded2;
    imp.handleType = type;
    imp.fd = fd;
    VkMemoryAllocateInfo ia{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ia.pNext = &imp;
    ia.allocationSize = req.size;
    ia.memoryTypeIndex = im.memoryType(req.memoryTypeBits & fp.memoryTypeBits, 0);
    VK(vkAllocateMemory(im.dev, &ia, nullptr, &i.mem));  // takes the fd
    fd = -1;
    VK(vkBindBufferMemory(im.dev, i.buf, i.mem, 0));
  } catch (...) {
#ifndef _WIN32
    if (fd >= 0) close(fd);
#endif
    i.destroy(im);
    e.destroy(ex);
    throw;
  }
  c.src = exportFromDst ? i : e;
  c.dst = exportFromDst ? e : i;
  return c;
}

void CrossBuffer::destroy(const Gpu& a, const Gpu& b) {
  src.destroy(a);
  dst.destroy(b);
#ifdef _WIN32
  _aligned_free(hostAlloc);
#else
  std::free(hostAlloc);
#endif
  hostAlloc = nullptr;
}

VkCommandBuffer allocCmd(const Gpu& g) {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = g.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer c;
  VK(vkAllocateCommandBuffers(g.dev, &ai, &c));
  return c;
}

VkFence createFence(const Gpu& g) {
  VkFenceCreateInfo ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence f;
  VK(vkCreateFence(g.dev, &ci, nullptr, &f));
  return f;
}

void beginCmd(VkCommandBuffer c) {
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(c, &bi));
}

void submitCmd(const Gpu& g, VkCommandBuffer c, VkFence f) {
  VK(vkEndCommandBuffer(c));
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &c;
  VK(vkQueueSubmit(g.queue, 1, &si, f));
}

void waitFence(const Gpu& g, VkFence f) {
  VK(vkWaitForFences(g.dev, 1, &f, VK_TRUE, 10'000'000'000ull));
  VK(vkResetFences(g.dev, 1, &f));
}

static void memBarrier(VkCommandBuffer c, VkPipelineStageFlags src,
                       VkAccessFlags sa, VkPipelineStageFlags dst, VkAccessFlags da) {
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = sa;
  b.dstAccessMask = da;
  vkCmdPipelineBarrier(c, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void fullBarrier(VkCommandBuffer c) {
  memBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
             VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

void crossBarrier(VkCommandBuffer c, const Gpu& g, VkBuffer b, Transfer kind, bool release,
                  bool ownership) {
  if (kind == Transfer::Staging) return;
  VkBufferMemoryBarrier m{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  m.srcAccessMask = release ? VK_ACCESS_TRANSFER_WRITE_BIT : 0;
  m.dstAccessMask = release ? 0 : VK_ACCESS_TRANSFER_READ_BIT;
  uint32_t other = kind == Transfer::DmaBuf && g.hasForeignQueue ? VK_QUEUE_FAMILY_FOREIGN_EXT
                                                                 : VK_QUEUE_FAMILY_EXTERNAL;
  if (ownership) {
    m.srcQueueFamilyIndex = release ? g.family : other;
    m.dstQueueFamilyIndex = release ? other : g.family;
  } else {
    m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    m.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    m.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
  }
  m.buffer = b;
  m.size = VK_WHOLE_SIZE;
  vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 1, &m, 0, nullptr);
}

void hostBarrier(VkCommandBuffer c) {
  memBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
             VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

void toGeneral(VkCommandBuffer c, VkImage img) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &b);
}

static VkBufferImageCopy region(const Image& i) {
  VkBufferImageCopy r{};
  r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.imageExtent = {i.w, i.h, 1};
  return r;
}

void copyImageToBuffer(VkCommandBuffer c, const Image& i, VkBuffer b) {
  auto r = region(i);
  vkCmdCopyImageToBuffer(c, i.img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &r);
}

void copyBufferToImage(VkCommandBuffer c, VkBuffer b, const Image& i) {
  auto r = region(i);
  vkCmdCopyBufferToImage(c, b, i.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
}
