// Self-contained measurement suite: detects the GPUs, runs the experiment matrix
// unattended and writes CSV / JSON / text results to one folder that can be sent back.
#include "suite.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "pipeline.hpp"

namespace fs = std::filesystem;
static const char* kVersion = "1.0";

static volatile std::sig_atomic_t g_stop = 0;
static void onSignal(int) { g_stop = 1; }

// ---- small helpers --------------------------------------------------------
static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  double x = p * double(v.size() - 1);
  size_t i = size_t(x), j = std::min(i + 1, v.size() - 1);
  return v[i] + (v[j] - v[i]) * (x - double(i));
}
static double mean(const std::vector<double>& v) {
  return v.empty() ? 0 : std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
}
static double sd(const std::vector<double>& v) {
  if (v.size() < 2) return 0;
  double m = mean(v), s = 0;
  for (double x : v) s += (x - m) * (x - m);
  return std::sqrt(s / double(v.size() - 1));
}
static double tcrit95(size_t n) {  // two-sided Student t, df = n-1
  static const double t[] = {0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
                             2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101,
                             2.093, 2.086};
  if (n < 2) return 0;
  return n - 1 < 21 ? t[n - 1] : 1.96;
}
static std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += char(c);
  }
  return o + "\"";
}
static std::string fmt(const char* f, ...) __attribute__((format(gnu_printf, 1, 2)));
static std::string fmt(const char* f, ...) {
  char b[512];
  va_list a;
  va_start(a, f);
  std::vsnprintf(b, sizeof b, f, a);
  va_end(a);
  return b;
}

// ---- machine information (no host name, user name or paths) -----------------
struct SysInfo {
  std::string os, cpu, powerPlan, acPower = "unknown";
  uint64_t ramMB = 0;
  unsigned logicalCpus = std::thread::hardware_concurrency();
};

static std::string trim(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  size_t i = 0;
  while (i < s.size() && s[i] == ' ') i++;
  return s.substr(i);
}

static std::string runCmd(const char* cmd) {
#ifdef _WIN32
  FILE* p = _popen(cmd, "r");
#else
  FILE* p = popen(cmd, "r");
#endif
  if (!p) return "";
  char b[256];
  std::string out;
  while (std::fgets(b, sizeof b, p)) out += b;
#ifdef _WIN32
  _pclose(p);
#else
  pclose(p);
#endif
  return out;
}

static SysInfo readSystem() {
  SysInfo s;
#ifdef _WIN32
  {
    typedef LONG(WINAPI * RtlGetVersionFn)(OSVERSIONINFOW*);
    OSVERSIONINFOW v{};
    v.dwOSVersionInfoSize = sizeof v;
    if (auto fn = (RtlGetVersionFn)GetProcAddress(GetModuleHandleA("ntdll.dll"), "RtlGetVersion"))
      if (fn(&v) == 0)
        s.os = fmt("Windows %lu.%lu build %lu", v.dwMajorVersion, v.dwMinorVersion,
                   v.dwBuildNumber);
    char cpu[256] = {};
    DWORD n = sizeof cpu;
    if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                     "ProcessorNameString", RRF_RT_REG_SZ, nullptr, cpu, &n) == ERROR_SUCCESS)
      s.cpu = trim(cpu);
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) s.ramMB = m.ullTotalPhys >> 20;
    SYSTEM_POWER_STATUS p{};
    if (GetSystemPowerStatus(&p))
      s.acPower = p.ACLineStatus == 1 ? "ac" : p.ACLineStatus == 0 ? "battery" : "unknown";
    std::string plan = runCmd("powercfg /getactivescheme 2>nul");
    auto a = plan.find('('), b = plan.rfind(')');
    if (a != std::string::npos && b != std::string::npos && b > a)
      s.powerPlan = plan.substr(a + 1, b - a - 1);
  }
#else
  s.os = trim(runCmd("uname -sr"));
  std::ifstream ci("/proc/cpuinfo");
  for (std::string l; std::getline(ci, l);)
    if (l.rfind("model name", 0) == 0) { s.cpu = trim(l.substr(l.find(':') + 1)); break; }
  std::ifstream mi("/proc/meminfo");
  for (std::string l; std::getline(mi, l);)
    if (l.rfind("MemTotal:", 0) == 0) { s.ramMB = std::strtoull(l.c_str() + 9, nullptr, 10) / 1024; break; }
  std::string ac = trim(runCmd("cat /sys/class/power_supply/A*/online 2>/dev/null | head -1"));
  s.acPower = ac == "1" ? "ac" : ac == "0" ? "battery" : "unknown";
  s.powerPlan = trim(runCmd("powerprofilesctl get 2>/dev/null"));
#endif
  return s;
}

static std::string acNow() {
#ifdef _WIN32
  SYSTEM_POWER_STATUS p{};
  if (GetSystemPowerStatus(&p)) return p.ACLineStatus == 1 ? "ac" : p.ACLineStatus == 0 ? "battery" : "unknown";
  return "unknown";
#else
  return readSystem().acPower;
#endif
}

static std::string gpuJson(const Gpu& g, const char* role) {
  uint64_t heap = 0;
  for (uint32_t i = 0; i < g.mem.memoryHeapCount; i++)
    if (g.mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      heap = std::max<uint64_t>(heap, g.mem.memoryHeaps[i].size);
  const auto& p = g.props;
  return fmt("{\"role\": \"%s\", \"name\": %s, \"vendor_id\": \"0x%04x\", \"device_id\": \"0x%04x\", "
             "\"type\": \"%s\", \"driver_name\": %s, \"driver_info\": %s, "
             "\"driver_version_raw\": %u, \"vulkan_api\": \"%u.%u.%u\", \"device_local_mb\": %llu, "
             "\"ext_memory_host\": %s, \"calibrated_timestamps\": %s, \"fp16\": %s, "
             "\"timestamp_period_ns\": %.3f}",
             role, jstr(p.deviceName).c_str(), p.vendorID, p.deviceID,
             p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete" : "integrated",
             jstr(g.driver.driverName).c_str(), jstr(g.driver.driverInfo).c_str(), p.driverVersion,
             VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
             VK_API_VERSION_PATCH(p.apiVersion), (unsigned long long)(heap >> 20),
             g.hasHostPtr ? "true" : "false", g.hasCalibrated ? "true" : "false",
             g.hasFp16 ? "true" : "false", double(p.limits.timestampPeriod));
}

// ---- experiment matrix ----------------------------------------------------
struct Case {
  std::string id;
  Config cfg;
  bool core = false;  // part of the --quick set
  bool needsFp16 = false;
};

struct RunRow {
  std::string caseId;
  int rep = 0, order = 0;
  double tStart = 0;
  Config cfg;
  uint32_t renderW = 0, renderH = 0;
  double payloadMB = 0;
  double meanMs = 0, medMs = 0, p95 = 0, p99 = 0, sdMs = 0, fps = 0;
  double stage[10] = {};
  double stutterPct = 0, cpuMsPerFrame = 0;
  uint32_t framesDone = 0;
  std::string ac, error;
};

static const char* kRunHeader =
    "submission_id,case,rep,order,t_start_s,mode,upscaler,transfer,inflight,out_w,out_h,"
    "scale,shadow,fp16,frames_requested,render_w,render_h,payload_mb,mean_frame_ms,median_frame_ms,"
    "p95_frame_ms,p99_frame_ms,sd_frame_ms,slow_frames_pct,cpu_ms_per_frame,frames_done,fps,render_ms,upscale_d_ms,copy_out_ms,memcpy_ms,"
    "copy_in_ms,upscale_i_ms,handoff_gap_ms,latency_ms,d_busy_ms,i_busy_ms,ac_power,error\n";

static std::string runLine(const std::string& id, const RunRow& r) {
  std::string e = r.error;
  for (char& c : e) if (c == ',' || c == '\n' || c == '\r' || c == '"') c = ';';
  std::string s = fmt("%s,%s,%d,%d,%.1f,%s,%s,%s,%u,%u,%u,%.2f,%u,%d,%u,%u,%u,%.3f,", id.c_str(),
                      r.caseId.c_str(), r.rep, r.order, r.tStart, modeName(r.cfg.mode),
                      r.cfg.upscaler == Upscaler::Fsr1 ? "fsr1" : "bilinear",
                      r.cfg.mode == Mode::Offload ? (r.cfg.transfer == Transfer::HostPtr ? "hostptr" : "staging") : "none",
                      r.cfg.inflight, r.cfg.outW, r.cfg.outH, r.cfg.scale, r.cfg.shadow,
                      r.cfg.fp16 ? 1 : 0, r.cfg.frames, r.renderW, r.renderH, r.payloadMB);
  s += fmt("%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.3f,%u,%.3f,", r.meanMs, r.medMs, r.p95, r.p99, r.sdMs, r.stutterPct,
           r.cpuMsPerFrame, r.framesDone, r.fps);
  for (double x : r.stage) s += fmt("%.4f,", x);
  return s + r.ac + "," + e + "\n";
}

static std::vector<Case> buildCases(bool hasFp16, Transfer xfer, uint32_t frames, uint32_t warmup) {
  std::vector<Case> cs;
  auto base = [&](Mode m, uint32_t k) {
    Config c;
    c.mode = m;
    c.inflight = k;
    c.transfer = xfer;
    c.frames = frames;
    c.warmup = warmup;
    c.outW = 2560;
    c.outH = 1440;
    c.scale = 1.5;
    c.shadow = 8;
    return c;
  };
  auto add = [&](const std::string& id, Config c, bool core = false, bool fp16 = false) {
    cs.push_back({id, c, core, fp16});
  };
  add("native_1440p", base(Mode::Native, 1), true);
  add("A_local_1440p", base(Mode::Local, 1), true);
  add("A_present_1440p", base(Mode::LocalPresent, 1), true);
  add("B_offload_sync_1440p", base(Mode::Offload, 1), true);
  add("C_offload_k2_1440p", base(Mode::Offload, 2), true);
  add("C_offload_k3_1440p", base(Mode::Offload, 3));
  { Config c = base(Mode::Offload, 2); c.transfer = Transfer::Staging; add("C_offload_k2_staging_1440p", c); }
  { Config c = base(Mode::LocalPresent, 1); c.scale = 2.0; add("A_present_1440p_x2", c); }
  { Config c = base(Mode::Offload, 2); c.scale = 2.0; add("C_offload_k2_1440p_x2", c); }
  { Config c = base(Mode::LocalPresent, 1); c.shadow = 2; add("A_present_1440p_light", c); }
  { Config c = base(Mode::Offload, 2); c.shadow = 2; add("C_offload_k2_1440p_light", c); }
  { Config c = base(Mode::LocalPresent, 1); c.shadow = 24; add("A_present_1440p_heavy", c); }
  { Config c = base(Mode::Offload, 2); c.shadow = 24; add("C_offload_k2_1440p_heavy", c); }
  { Config c = base(Mode::LocalPresent, 1); c.outW = 1920; c.outH = 1080; add("A_present_1080p", c); }
  { Config c = base(Mode::Offload, 2); c.outW = 1920; c.outH = 1080; add("C_offload_k2_1080p", c); }
  { Config c = base(Mode::LocalPresent, 1); c.outW = 3840; c.outH = 2160; c.frames = std::max(60u, frames / 2); add("A_present_2160p", c); }
  { Config c = base(Mode::Offload, 2); c.outW = 3840; c.outH = 2160; c.frames = std::max(60u, frames / 2); add("C_offload_k2_2160p", c); }
  { Config c = base(Mode::Offload, 2); c.upscaler = Upscaler::Bilinear; add("C_offload_k2_1440p_bilinear", c); }
  { Config c = base(Mode::LocalPresent, 1); c.fp16 = true; add("A_present_1440p_fp16", c, false, true); }
  { Config c = base(Mode::Offload, 2); c.fp16 = true; add("C_offload_k2_1440p_fp16", c, false, true); }
  (void)hasFp16;
  return cs;
}

// CPU time (user + kernel) consumed by this process so far, in seconds.
static double processCpuSeconds() {
#ifdef _WIN32
  FILETIME c, e, k, u;
  if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return 0;
  auto t = [](FILETIME f) { return double((uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 1e-7; };
  return t(k) + t(u);
#else
  timespec ts{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
#endif
}

static RunRow measure(VkInstance inst, Gpu& D, Gpu& I, const Case& c, int rep, int order, double t0) {
  RunRow r;
  r.caseId = c.id;
  r.rep = rep;
  r.order = order;
  r.cfg = c.cfg;
  r.tStart = double(hostNowNs()) / 1e9 - t0;
  r.ac = acNow();
  try {
    const double cpu0 = processCpuSeconds();
    Config cfg = c.cfg;
    if (!cfg.verify) cfg.maxSeconds = 40;  // never let one run stall an unattended study
    RunResult res = runExperiment(inst, D, I, cfg);
    const double cpu = processCpuSeconds() - cpu0;
    r.framesDone = uint32_t(res.frames.size());
    r.cpuMsPerFrame = cpu * 1e3 / double(res.frames.size() + cfg.warmup);
    r.renderW = res.renderW;
    r.renderH = res.renderH;
    r.payloadMB = double(res.transferBytes) / 1e6;
    std::vector<double> ft;
    for (const auto& s : res.frames) ft.push_back(s.frameTime);
    r.meanMs = mean(ft);
    r.medMs = pct(ft, 0.5);
    r.p95 = pct(ft, 0.95);
    r.p99 = pct(ft, 0.99);
    r.sdMs = sd(ft);
    {
      size_t slow = 0;
      for (double x : ft) slow += x > 1.5 * r.medMs;
      r.stutterPct = ft.empty() ? 0 : 100.0 * double(slow) / double(ft.size());
    }
    r.fps = r.medMs > 0 ? 1000.0 / r.medMs : 0;
    double FrameStats::*mem[10] = {&FrameStats::render,   &FrameStats::upscaleD,
                                   &FrameStats::copyOut,  &FrameStats::memcpyMs,
                                   &FrameStats::copyIn,   &FrameStats::upscaleI,
                                   &FrameStats::handoffGap, &FrameStats::latency,
                                   &FrameStats::dBusy,    &FrameStats::iBusy};
    for (int k = 0; k < 10; k++) {
      std::vector<double> v;
      for (const auto& s : res.frames) v.push_back(s.*mem[k]);
      r.stage[k] = pct(v, 0.5);
    }
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

static void waitEnter() {
#ifdef _WIN32
  std::printf("\nPress Enter to close this window...");
  std::fflush(stdout);
  std::getchar();
#endif
}

// ---- main entry -----------------------------------------------------------
int runSuite(const SuiteOptions& o) {
  std::signal(SIGINT, onSignal);
  std::random_device rd;
  uint32_t idNum = rd();
  std::string id = fmt("%08x", idNum);
  std::mt19937 rng(idNum);

  std::printf(
      "\n=== Hybrid GPU upscaling benchmark %s (submission %s) ===\n"
      "Measures whether upscaling on the integrated GPU instead of the discrete GPU pays off.\n"
      "It records GPU/CPU model names, driver versions, OS build and timings. It does NOT record\n"
      "your name, computer name, files or network information.\n\n",
      kVersion, id.c_str());

  SysInfo sys = readSystem();
  std::printf("System : %s | %s | %llu MB RAM | power: %s (%s)\n", sys.os.c_str(), sys.cpu.c_str(),
              (unsigned long long)sys.ramMB, sys.acPower.c_str(), sys.powerPlan.c_str());

  fs::path out = o.outDir.empty() ? fs::path("hybrid_results_" + id) : fs::path(o.outDir);
  std::error_code ec;
  fs::create_directories(out, ec);
  if (ec) {
    out = fs::temp_directory_path() / ("hybrid_results_" + id);
    fs::create_directories(out, ec);
  }

  auto writeText = [&](const char* name, const std::string& s) {
    std::ofstream f(out / name, std::ios::binary);
    f << s;
  };

  VkInstance inst = createInstance(false, {});
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> pds(n);
  vkEnumeratePhysicalDevices(inst, &n, pds.data());
  VkPhysicalDevice dp = VK_NULL_HANDLE, ip = VK_NULL_HANDLE;
  std::string seen;
  for (auto pd : pds) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    seen += fmt("%s%s [%s]", seen.empty() ? "" : ", ", p.deviceName,
                p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? "discrete"
                : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated"
                                                                         : "other");
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !dp) dp = pd;
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && !ip) ip = pd;
  }
  std::printf("Vulkan GPUs: %s\n", seen.empty() ? "none" : seen.c_str());
  std::string sysJson = fmt("  \"suite_version\": \"%s\",\n  \"submission_id\": \"%s\",\n  \"os\": %s,\n  "
                            "\"cpu\": %s,\n  \"logical_cpus\": %u,\n  \"ram_mb\": %llu,\n  "
                            "\"power_plan\": %s,\n  \"ac_power_at_start\": \"%s\",\n  \"vulkan_gpus_seen\": %s,\n",
                            kVersion, id.c_str(), jstr(sys.os).c_str(), jstr(sys.cpu).c_str(),
                            sys.logicalCpus, (unsigned long long)sys.ramMB, jstr(sys.powerPlan).c_str(),
                            sys.acPower.c_str(), jstr(seen).c_str());
  std::time_t now = std::time(nullptr);
  char date[32];
  std::strftime(date, sizeof date, "%Y-%m-%d", std::gmtime(&now));
  sysJson += fmt("  \"date_utc\": \"%s\",\n", date);

  if (!dp || !ip) {
    std::string why = "This test needs one discrete GPU and one integrated GPU that Windows exposes to "
                      "Vulkan at the same time. Laptops in 'discrete GPU only' (MUX) mode, desktops "
                      "without an iGPU, and machines with only one GPU cannot run it.";
    writeText("system.json", "{\n" + sysJson + "  \"status\": \"unsupported\",\n  \"reason\": " + jstr(why) + "\n}\n");
    std::printf("\nCannot run: %s\nA short note was saved to %s - sending that is still useful.\n", why.c_str(),
                out.string().c_str());
    destroyInstance(inst);
    if (!o.noPause) waitEnter();
    return 4;
  }

  Gpu D, I;
  D.init(dp, false);
  I.init(ip, false);
  std::printf("D-GPU  : %s (driver %s)\nI-GPU  : %s (driver %s)\n", D.props.deviceName,
              D.driver.driverInfo, I.props.deviceName, I.driver.driverInfo);

  if (sys.acPower == "battery" && !o.allowBattery) {
    std::printf("\nThe laptop is running on battery. Plug it in (batteries throttle the GPUs and spoil the\n"
                "measurements), then start the program again.\n");
    D.destroy(); I.destroy(); destroyInstance(inst);
    if (!o.noPause) waitEnter();
    return 5;
  }

  // ---- hand-off feasibility and integrity check ----
  std::string verifyJson = "[";
  Transfer xfer = Transfer::Staging;
  bool hostptrOk = false;
  {
    for (Transfer t : {Transfer::HostPtr, Transfer::Staging}) {
      if (t == Transfer::HostPtr && !(D.hasHostPtr && I.hasHostPtr)) {
        verifyJson += std::string(verifyJson.size() > 1 ? "," : "") +
                      "{\"transfer\": \"hostptr\", \"result\": \"unsupported\"}";
        continue;
      }
      Config c;
      c.mode = Mode::Offload;
      c.transfer = t;
      c.inflight = 2;
      c.frames = 120;
      c.warmup = 10;
      c.verify = true;
      std::string name = t == Transfer::HostPtr ? "hostptr" : "staging", res;
      bool ok = false;
      try {
        RunResult r = runExperiment(inst, D, I, c);
        ok = r.corrupted == 0 && r.verified > 0;
        res = fmt("{\"transfer\": \"%s\", \"result\": \"%s\", \"verified_frames\": %u, \"corrupted_frames\": %u}",
                  name.c_str(), ok ? "ok" : "corrupted", r.verified, r.corrupted);
      } catch (const std::exception& e) {
        res = fmt("{\"transfer\": \"%s\", \"result\": \"error\", \"message\": %s}", name.c_str(), jstr(e.what()).c_str());
      }
      std::printf("Hand-off check (%s): %s\n", name.c_str(), ok ? "OK" : "FAILED");
      verifyJson += std::string(verifyJson.size() > 1 ? "," : "") + res;
      if (t == Transfer::HostPtr && ok) { hostptrOk = true; xfer = Transfer::HostPtr; }
      if (t == Transfer::Staging && !ok && !hostptrOk) {
        verifyJson += "]";
        writeText("system.json", "{\n" + sysJson + "  \"gpus\": [" + gpuJson(D, "dgpu") + ", " + gpuJson(I, "igpu") +
                                     "],\n  \"status\": \"handoff_failed\",\n  \"handoff_checks\": " + verifyJson + "\n}\n");
        std::printf("\nNo working GPU-to-GPU hand-off path was found; details saved to %s.\n", out.string().c_str());
        D.destroy(); I.destroy(); destroyInstance(inst);
        if (!o.noPause) waitEnter();
        return 6;
      }
    }
  }
  verifyJson += "]";

  std::vector<Case> all = buildCases(D.hasFp16 && I.hasFp16, xfer, o.quick ? 60 : 300, o.quick ? 20 : 60);
  std::vector<Case> cases;
  for (auto& c : all) {
    if (o.quick && !c.core) continue;
    if (c.needsFp16 && !(D.hasFp16 && I.hasFp16)) continue;
    if (c.cfg.transfer == Transfer::HostPtr && c.cfg.mode == Mode::Offload && !hostptrOk) continue;
    cases.push_back(c);
  }
  int reps = o.reps > 0 ? o.reps : (o.quick ? 1 : 5);
  int cool = o.cooldown >= 0 ? o.cooldown : (o.quick ? 1 : 6);

  writeText("system.json", "{\n" + sysJson + "  \"gpus\": [" + gpuJson(D, "dgpu") + ", " + gpuJson(I, "igpu") +
                               "],\n  \"status\": \"running\",\n  \"main_transfer\": \"" +
                               (xfer == Transfer::HostPtr ? "hostptr" : "staging") +
                               "\",\n  \"handoff_checks\": " + verifyJson + ",\n  \"reps\": " +
                               std::to_string(reps) + ",\n  \"cases\": " + std::to_string(cases.size()) + "\n}\n");

  int total = reps * int(cases.size());
  std::printf("\nPlan: %zu configurations x %d repetitions = %d runs, about %d minutes.\n"
              "Results folder: %s\n",
              cases.size(), reps, total, std::max(1, total * (o.quick ? 5 : 20) / 60),
              fs::absolute(out).string().c_str());
  std::printf("Please: keep the charger plugged in, close browsers/games/video, set Windows power mode to\n"
              "'Best performance', and leave the computer alone until it finishes.\n");
  if (!o.assumeYes) {
    std::printf("\nPress Enter to start (Ctrl+C stops early and keeps what was measured)... ");
    std::fflush(stdout);
    std::getchar();
  }

  std::ofstream runs(out / "runs.csv", std::ios::binary);
  runs << kRunHeader << std::flush;
  std::vector<RunRow> rows;
  double t0 = double(hostNowNs()) / 1e9;

  // discarded warm-up so clocks are up before the first measurement
  std::printf("\nWarming up GPUs...\n");
  {
    Case w = cases[std::min<size_t>(2, cases.size() - 1)];
    w.cfg.frames = o.quick ? 60 : 600;
    measure(inst, D, I, w, 0, 0, t0);
  }

  int done = 0, consecutiveFail = 0;
  for (int rep = 1; rep <= reps && !g_stop; rep++) {
    std::vector<size_t> order(cases.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    for (size_t idx : order) {
      if (g_stop) break;
      const Case& c = cases[idx];
      RunRow r = measure(inst, D, I, c, rep, ++done, t0);
      rows.push_back(r);
      runs << runLine(id, r) << std::flush;
      if (r.error.empty()) {
        consecutiveFail = 0;
        std::printf("[%3d/%d] rep %d  %-30s %7.2f ms/frame  %6.1f fps\n", done, total, rep, c.id.c_str(), r.medMs, r.fps);
      } else {
        consecutiveFail++;
        std::printf("[%3d/%d] rep %d  %-30s FAILED: %s\n", done, total, rep, c.id.c_str(), r.error.c_str());
      }
      if (consecutiveFail >= 4) { g_stop = 1; std::printf("Too many consecutive failures - stopping.\n"); break; }
      std::this_thread::sleep_for(std::chrono::seconds(cool));
    }
    if (rep < reps && !g_stop) std::this_thread::sleep_for(std::chrono::seconds(o.quick ? 1 : 20));
  }
  runs.close();

  // ---- summary ----
  std::map<std::string, std::vector<const RunRow*>> by;
  for (const auto& r : rows) if (r.error.empty()) by[r.caseId].push_back(&r);
  std::ostringstream sum;
  sum << "submission_id,case,n_runs,mean_frame_ms,sd_between_runs_ms,ci95_ms,mean_fps,"
         "mean_p95_ms,mean_p99_ms,mean_slow_frames_pct,mean_cpu_ms_per_frame,mean_latency_ms,mean_upscale_d_ms,mean_upscale_i_ms,mean_copy_out_ms,"
         "mean_memcpy_ms,mean_copy_in_ms\n";
  for (const auto& c : cases) {
    auto it = by.find(c.id);
    if (it == by.end()) continue;
    std::vector<double> m, p95, p99, slow, cpu, lat, ud, ui, co, mc, ci;
    for (auto* r : it->second) {
      m.push_back(r->meanMs); p95.push_back(r->p95); p99.push_back(r->p99);
      slow.push_back(r->stutterPct); cpu.push_back(r->cpuMsPerFrame); lat.push_back(r->stage[7]);
      ud.push_back(r->stage[1]); ui.push_back(r->stage[5]); co.push_back(r->stage[2]);
      mc.push_back(r->stage[3]); ci.push_back(r->stage[4]);
    }
    double s = sd(m);
    sum << fmt("%s,%s,%zu,%.4f,%.4f,%.4f,%.2f,%.4f,%.4f,%.2f,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", id.c_str(), c.id.c_str(),
               m.size(), mean(m), s, tcrit95(m.size()) * s / std::sqrt(double(m.size())),
               mean(m) > 0 ? 1000.0 / mean(m) : 0.0, mean(p95), mean(p99), mean(slow), mean(cpu), mean(lat), mean(ud), mean(ui), mean(co),
               mean(mc), mean(ci));
  }
  writeText("summary.csv", sum.str());

  // paired speed-ups by repetition
  auto ratio = [&](const std::string& base, const std::string& test, double& m, double& ci, size_t& n) {
    std::map<int, double> a, b;
    for (auto* r : by[base]) a[r->rep] = r->meanMs;
    for (auto* r : by[test]) b[r->rep] = r->meanMs;
    std::vector<double> v;
    for (auto& [rep, x] : a) if (b.count(rep) && b[rep] > 0) v.push_back((x / b[rep] - 1.0) * 100.0);
    n = v.size();
    m = mean(v);
    ci = n > 1 ? tcrit95(n) * sd(v) / std::sqrt(double(n)) : 0;
    return n > 0;
  };
  std::ostringstream rep;
  rep << "Hybrid GPU upscaling benchmark - submission " << id << "\n\n"
      << "D-GPU: " << D.props.deviceName << "\nI-GPU: " << I.props.deviceName << "\nSystem: " << sys.os << " | "
      << sys.cpu << " | power plan " << sys.powerPlan << "\nHand-off used: "
      << (xfer == Transfer::HostPtr ? "shared host pointer" : "staging (CPU copy)") << "\n\n"
      << "Frame-rate change of the split pipeline relative to baseline (positive = split is faster)\n"
      << "mean over repetitions, paired by repetition, 95% CI\n";
  struct Pair { const char* label; const char* base; const char* test; } pairs[] = {
      {"1440p x1.5  synchronous offload vs D-GPU only      ", "A_local_1440p", "B_offload_sync_1440p"},
      {"1440p x1.5  pipelined offload (K=2) vs D-GPU only  ", "A_local_1440p", "C_offload_k2_1440p"},
      {"1440p x1.5  pipelined offload (K=2) vs D-GPU+present", "A_present_1440p", "C_offload_k2_1440p"},
      {"1440p x1.5  pipelined offload (K=3) vs D-GPU+present", "A_present_1440p", "C_offload_k3_1440p"},
      {"1440p x1.5  pipelined, staging copy vs D-GPU+present", "A_present_1440p", "C_offload_k2_staging_1440p"},
      {"1440p x2.0  pipelined offload (K=2) vs D-GPU+present", "A_present_1440p_x2", "C_offload_k2_1440p_x2"},
      {"1440p light scene (2 rays)   vs D-GPU+present      ", "A_present_1440p_light", "C_offload_k2_1440p_light"},
      {"1440p heavy scene (24 rays)  vs D-GPU+present      ", "A_present_1440p_heavy", "C_offload_k2_1440p_heavy"},
      {"1080p x1.5  pipelined offload (K=2) vs D-GPU+present", "A_present_1080p", "C_offload_k2_1080p"},
      {"2160p x1.5  pipelined offload (K=2) vs D-GPU+present", "A_present_2160p", "C_offload_k2_2160p"},
      {"1440p FP16  pipelined offload (K=2) vs D-GPU+present", "A_present_1440p_fp16", "C_offload_k2_1440p_fp16"},
  };
  for (auto& p : pairs) {
    double m, ci;
    size_t n;
    if (ratio(p.base, p.test, m, ci, n)) rep << fmt("  %s  %+6.1f%%  (+/- %.1f, n=%zu)\n", p.label, m, ci, n);
  }
  rep << "\nMean frame time (ms), all configurations\n";
  for (const auto& c : cases) {
    auto it = by.find(c.id);
    if (it == by.end()) continue;
    std::vector<double> m;
    for (auto* r : it->second) m.push_back(r->meanMs);
    rep << fmt("  %-30s %8.3f  (sd %.3f, n=%zu)\n", c.id.c_str(), mean(m), sd(m), m.size());
  }
  int failed = 0;
  for (const auto& r : rows) failed += !r.error.empty();
  rep << fmt("\nCompleted runs: %zu, failed: %d%s\n", rows.size() - size_t(failed), failed, g_stop ? " (stopped early)" : "");
  writeText("report.txt", rep.str());
  writeText("system.json", "{\n" + sysJson + "  \"gpus\": [" + gpuJson(D, "dgpu") + ", " + gpuJson(I, "igpu") +
                               "],\n  \"status\": \"" + (g_stop ? "stopped_early" : "complete") +
                               "\",\n  \"main_transfer\": \"" + (xfer == Transfer::HostPtr ? "hostptr" : "staging") +
                               "\",\n  \"handoff_checks\": " + verifyJson + ",\n  \"ac_power_at_end\": \"" + acNow() +
                               "\",\n  \"reps\": " + std::to_string(reps) + ",\n  \"cases\": " +
                               std::to_string(cases.size()) + ",\n  \"runs_completed\": " +
                               std::to_string(rows.size() - size_t(failed)) + ",\n  \"runs_failed\": " +
                               std::to_string(failed) + "\n}\n");

  std::printf("\n%s\nDone. Please send the whole folder:\n  %s\n(zip it first - it is only a few hundred KB)\n",
              rep.str().c_str(), fs::absolute(out).string().c_str());
  D.destroy();
  I.destroy();
  destroyInstance(inst);
  if (!o.noPause) waitEnter();
  return 0;
}
