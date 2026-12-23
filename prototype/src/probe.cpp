// Feasibility gate: which cross-device paths work on this driver pair, and do
// they carry data intact in the direction the pipeline needs (D-GPU -> I-GPU)?
#include <cstdio>
#include <cstring>

#include "pipeline.hpp"

// Returns the number of passes in which the I-GPU did not see exactly what the
// D-GPU wrote. A 4K frame per pass; content changes every pass, as in a frame loop.
static uint32_t roundTrip(Gpu& d, Gpu& i, Transfer kind, bool exportFromDst, bool ownership,
                          uint32_t passes) {
  const VkDeviceSize size = 3840 * 2160 * 4;
  CrossBuffer x = createCrossBuffer(d, i, size, kind, exportFromDst);
  const VkMemoryPropertyFlags host =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  Buffer in = createBuffer(d, size, host);
  Buffer out = createBuffer(i, size, host, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  VkCommandBuffer cd = allocCmd(d), ci = allocCmd(i);
  VkFence fd = createFence(d), fi = createFence(i);
  uint32_t failed = 0;
  for (uint32_t pass = 1; pass <= passes; pass++) {
    auto* p = static_cast<uint32_t*>(in.map);
    for (size_t k = 0; k < size / 4; k++) p[k] = uint32_t(k) * 2654435761u + pass;
    VkBufferCopy r{0, 0, size};
    beginCmd(cd);
    vkCmdCopyBuffer(cd, in.buf, x.src.buf, 1, &r);
    if (kind != Transfer::Staging) crossBarrier(cd, d, x.src.buf, kind, true, ownership);
    hostBarrier(cd);
    submitCmd(d, cd, fd);
    waitFence(d, fd);
    if (kind == Transfer::Staging) std::memcpy(x.dst.map, x.src.map, size);
    beginCmd(ci);
    if (kind != Transfer::Staging) crossBarrier(ci, i, x.dst.buf, kind, false, ownership);
    vkCmdCopyBuffer(ci, x.dst.buf, out.buf, 1, &r);
    hostBarrier(ci);
    submitCmd(i, ci, fi);
    waitFence(i, fi);
    bool ok = std::memcmp(in.map, out.map, size) == 0;
    if (!ok && failed++ < 3) {
      const auto* q = static_cast<const uint32_t*>(out.map);
      size_t bad = 0, zero = 0;
      for (size_t k = 0; k < size / 4; k++) {
        bad += p[k] != q[k];
        zero += q[k] == 0;
      }
      std::printf("      pass %u: %zu of %zu words wrong, %zu read as zero\n", pass, bad,
                  size_t(size / 4), zero);
    }
  }
  vkDestroyFence(d.dev, fd, nullptr);
  vkDestroyFence(i.dev, fi, nullptr);
  in.destroy(d);
  out.destroy(i);
  x.destroy(d, i);
  return failed;
}

int runProbe(Gpu& d, Gpu& i) {
  for (const Gpu* g : {&d, &i})
    std::printf("%-6s %s | driver %s %s | Vulkan %u.%u.%u\n",
                g == &d ? "D-GPU" : "I-GPU", g->props.deviceName,
                g->driver.driverName, g->driver.driverInfo,
                VK_API_VERSION_MAJOR(g->props.apiVersion),
                VK_API_VERSION_MINOR(g->props.apiVersion),
                VK_API_VERSION_PATCH(g->props.apiVersion));
  struct Case {
    const char* name;
    Transfer kind;
    bool exportFromDst;
  } cases[] = {
      {"staging (CPU copy)", Transfer::Staging, true},
      {"shared host pointer", Transfer::HostPtr, true},
      {"dma-buf, exported by I-GPU", Transfer::DmaBuf, true},
      {"dma-buf, exported by D-GPU", Transfer::DmaBuf, false},
  };
  const uint32_t passes = 300;
  int working = 0;
  for (const auto& c : cases)
    for (bool ownership : {false, true}) {
      if (c.kind == Transfer::Staging && ownership) continue;  // no shared memory
      const char* how = c.kind == Transfer::Staging ? ""
                        : ownership ? ", with ownership transfer"
                                    : ", without ownership transfer";
      try {
        uint32_t bad = roundTrip(d, i, c.kind, c.exportFromDst, ownership, passes);
        std::printf("%s  %s%s: %u of %u passes corrupted\n", bad ? "FAIL" : "PASS", c.name,
                    how, bad, passes);
        working += !bad;
      } catch (const std::exception& e) {
        std::printf("FAIL  %s%s: %s\n", c.name, how, e.what());
      }
    }
  std::printf("calibrated timestamps: D-GPU %s, I-GPU %s\n",
              d.hasCalibrated ? "yes" : "no", i.hasCalibrated ? "yes" : "no");
  return working ? 0 : 1;
}
