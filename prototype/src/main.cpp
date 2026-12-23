#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>

#include "pipeline.hpp"
#include "suite.hpp"
#include "window.hpp"

static const char* kUsage = R"(hybrid_upscale - D-GPU render / I-GPU upscale benchmark

  (no arguments)          open the live demo (study instead if built without a window system)
  --test                  unattended study (alias --suite); writes hybrid_results_<id>/ (CSV/JSON/report)
      --quick  --reps N  --cooldown S  --out DIR  --allow-battery  --yes  --no-pause
  --demo                  guided on-screen demo: tests the 3 set-ups, then shows a result screen
      --dwell S  --demo-mode N  (seconds per step, default 10; three tests; N = 1/2/3 starts in free play)
  --probe                 test cross-device sharing paths and exit
  --mode M                native | local | local-present | offload (default)
  --upscaler U            fsr1 (default) | bilinear
  --transfer T            hostptr (default) | staging
  --output WxH            output resolution (default 2560x1440)
  --scale S               per-axis upscale factor (default 1.5)
  --aa N                  N*N samples per rendered pixel (default 2)
  --shadow N              shadow rays per hit, workload knob (default 8)
  --inflight K            1 = synchronous (default), 2..8 = pipelined
  --frames N --warmup N   measured / discarded frames (300 / 60)
  --fp16                  16-bit FSR 1 path
  --sharpness S           RCAS sharpness in stops (default 0.2)
  --window                live view presented by the I-GPU (Esc quits)
  --verify                check every hand-off byte for byte (not for timing)
  --hash-log FILE         with --verify: one hash per frame of the D-GPU output
  --csv FILE              write per-frame measurements
  --dump DIR --dump-frames a,b,c   save output frames as PPM
  --validate              enable the Khronos validation layer
)";

static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  double x = p * double(v.size() - 1);
  size_t i = size_t(x);
  size_t j = std::min(i + 1, v.size() - 1);
  return v[i] + (v[j] - v[i]) * (x - double(i));
}

static int suiteMain(int argc, char** argv) {
  SuiteOptions o;
  for (int a = 1; a < argc; a++) {
    std::string k = argv[a];
    auto val = [&]() -> std::string {
      if (a + 1 >= argc) throw std::runtime_error(k + " needs a value");
      return argv[++a];
    };
    if (k == "--suite" || k == "--test") continue;
    else if (k == "--quick") o.quick = true;
    else if (k == "--allow-battery") o.allowBattery = true;
    else if (k == "--no-pause") o.noPause = true;
    else if (k == "--yes") o.assumeYes = true;
    else if (k == "--reps") o.reps = std::stoi(val());
    else if (k == "--cooldown") o.cooldown = std::stoi(val());
    else if (k == "--out") o.outDir = val();
    else throw std::runtime_error("unknown suite option " + k);
  }
  return runSuite(o);
}

int main(int argc, char** argv) {
  // No arguments: open the live demo. Builds without a window system (the Windows
  // volunteer .exe) run the study instead, so double-clicking still does something useful.
  bool suite = argc == 1 && !windowSupported();
  for (int a = 1; a < argc; a++)
    if (std::string(argv[a]) == "--suite" || std::string(argv[a]) == "--test") suite = true;
  std::vector<char*> demoArgs;
  if (argc == 1 && windowSupported()) {
    static char prog[] = "hybrid_upscale", flag[] = "--demo";
    demoArgs = {prog, flag};
    argc = 2;
    argv = demoArgs.data();
  }
  if (suite) {
    try {
      return suiteMain(argc, argv);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "\nerror: %s\n", e.what());
      std::fprintf(stderr, "Vulkan drivers for both GPUs must be installed (update the graphics drivers).\n");
#ifdef _WIN32
      std::fprintf(stderr, "Press Enter to close...");
      std::getchar();
#endif
      return 1;
    }
  }
  Config cfg;
  bool probe = false, validate = false, demo = false;
  double dwell = 10;
  int demoMode = -1;
  try {
    for (int a = 1; a < argc; a++) {
      std::string k = argv[a];
      auto val = [&]() -> std::string {
        if (a + 1 >= argc) throw std::runtime_error(k + " needs a value");
        return argv[++a];
      };
      auto pick = [&](const std::string& v, std::initializer_list<const char*> names) {
        int i = 0;
        for (const char* n : names) {
          if (v == n) return i;
          i++;
        }
        throw std::runtime_error("bad value for " + k + ": " + v);
      };
      if (k == "--probe") probe = true;
      else if (k == "--demo") demo = true, cfg.window = true;
      else if (k == "--dwell") dwell = std::stod(val());
      else if (k == "--demo-mode") demoMode = std::stoi(val()) - 1;
      else if (k == "--validate") validate = true;
      else if (k == "--mode")
        cfg.mode = Mode(pick(val(), {"native", "local", "local-present", "offload"}));
      else if (k == "--upscaler") cfg.upscaler = Upscaler(pick(val(), {"bilinear", "fsr1"}));
      else if (k == "--transfer")
        cfg.transfer = Transfer(pick(val(), {"staging", "hostptr", "dmabuf"}));
      else if (k == "--output") {
        std::string v = val();
        if (std::sscanf(v.c_str(), "%ux%u", &cfg.outW, &cfg.outH) != 2)
          throw std::runtime_error("--output expects WxH");
      } else if (k == "--scale") cfg.scale = std::stod(val());
      else if (k == "--aa") cfg.aa = uint32_t(std::stoul(val()));
      else if (k == "--shadow") cfg.shadow = uint32_t(std::stoul(val()));
      else if (k == "--inflight") cfg.inflight = uint32_t(std::stoul(val()));
      else if (k == "--frames") cfg.frames = uint32_t(std::stoul(val()));
      else if (k == "--warmup") cfg.warmup = uint32_t(std::stoul(val()));
      else if (k == "--fp16") cfg.fp16 = true;
      else if (k == "--sharpness") cfg.sharpness = std::stof(val());
      else if (k == "--window") cfg.window = true;
      else if (k == "--verify") cfg.verify = true;
      else if (k == "--hash-log") cfg.verify = true, cfg.hashLog = val();
      else if (k == "--csv") cfg.csv = val();
      else if (k == "--dump") cfg.dumpDir = val();
      else if (k == "--dump-frames") {
        std::stringstream ss(val());
        for (std::string t; std::getline(ss, t, ',');)
          cfg.dumpFrames.push_back(uint32_t(std::stoul(t)));
      } else if (k == "--help" || k == "-h") {
        std::fputs(kUsage, stdout);
        return 0;
      } else
        throw std::runtime_error("unknown option " + k + " (see --help)");
    }
    if (cfg.transfer == Transfer::DmaBuf && !probe)
      throw std::runtime_error(
          "dma-buf is probe-only: it did not carry data reliably between the tested "
          "drivers (see --probe)");
    if (!(cfg.scale >= 1.0 && cfg.scale <= 4.0)) throw std::runtime_error("--scale must be 1..4");
    if (!cfg.dumpFrames.empty() && cfg.dumpDir.empty()) cfg.dumpDir = ".";
    if (!cfg.dumpDir.empty()) std::filesystem::create_directories(cfg.dumpDir);
    if (cfg.window && !windowSupported()) throw std::runtime_error("built without GLFW");

    std::vector<const char*> ext;
    if (cfg.window) ext = windowInstanceExtensions();
    VkInstance inst = createInstance(validate, ext);

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    VkPhysicalDevice dp = VK_NULL_HANDLE, ip = VK_NULL_HANDLE;
    for (auto pd : pds) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(pd, &p);
      if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !dp) dp = pd;
      if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && !ip) ip = pd;
    }
    if (!dp || !ip) throw std::runtime_error("need one discrete and one integrated GPU");
    Gpu D, I;
    D.init(dp, false);
    I.init(ip, cfg.window);

    int rc = 0;
    if (demo) {
      rc = runDemo(inst, D, I, cfg, dwell, demoMode);
    } else if (probe) {
      rc = runProbe(D, I);
    } else {
      RunResult r = runExperiment(inst, D, I, cfg);
      if (!cfg.csv.empty()) {
        FILE* f = std::fopen(cfg.csv.c_str(), "w");
        if (!f) throw std::runtime_error("cannot write " + cfg.csv);
        std::fprintf(f,
                     "frame,render_ms,upscale_dgpu_ms,copy_out_ms,memcpy_ms,copy_in_ms,"
                     "upscale_igpu_ms,dgpu_busy_ms,igpu_busy_ms,handoff_gap_ms,"
                     "latency_ms,frame_time_ms\n");
        for (const auto& s : r.frames)
          std::fprintf(f, "%u,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                       s.frame, s.render, s.upscaleD, s.copyOut, s.memcpyMs, s.copyIn,
                       s.upscaleI, s.dBusy, s.iBusy, s.handoffGap, s.latency, s.frameTime);
        std::fclose(f);
      }
      auto col = [&](double FrameStats::*m, double p) {
        std::vector<double> v;
        for (const auto& s : r.frames)
          if (s.*m != 0 || m != &FrameStats::frameTime) v.push_back(s.*m);
        return percentile(v, p);
      };
      std::printf("%s upscaler=%s transfer=%s inflight=%u render=%ux%u output=%ux%u "
                  "payload=%.2f MB frames=%zu\n",
                  modeName(cfg.mode), cfg.upscaler == Upscaler::Fsr1 ? "fsr1" : "bilinear",
                  r.transferBytes ? transferName(cfg.transfer) : "none", cfg.inflight,
                  r.renderW, r.renderH, cfg.outW, cfg.outH, r.transferBytes / 1e6,
                  r.frames.size());
      struct {
        const char* name;
        double FrameStats::*m;
      } rows[] = {{"render (D)", &FrameStats::render},
                  {"upscale (D)", &FrameStats::upscaleD},
                  {"copy out (D)", &FrameStats::copyOut},
                  {"memcpy (CPU)", &FrameStats::memcpyMs},
                  {"copy in (I)", &FrameStats::copyIn},
                  {"upscale (I)", &FrameStats::upscaleI},
                  {"hand-off gap", &FrameStats::handoffGap},
                  {"latency", &FrameStats::latency},
                  {"frame time", &FrameStats::frameTime}};
      std::printf("  %-14s %9s %9s %9s  (ms)\n", "stage", "median", "p95", "p99");
      for (const auto& row : rows)
        std::printf("  %-14s %9.3f %9.3f %9.3f\n", row.name, col(row.m, 0.5),
                    col(row.m, 0.95), col(row.m, 0.99));
      double med = col(&FrameStats::frameTime, 0.5);
      if (med > 0) std::printf("  throughput %.1f fps\n", 1000.0 / med);
      if (!cfg.hashLog.empty()) {
        FILE* f = std::fopen(cfg.hashLog.c_str(), "w");
        if (!f) throw std::runtime_error("cannot write " + cfg.hashLog);
        for (uint64_t h : r.hashes) std::fprintf(f, "%016llx\n", (unsigned long long)h);
        std::fclose(f);
      }
      if (cfg.verify) {
        std::printf("  verify: %u of %u hand-offs corrupted (worst %llu bytes)\n",
                    r.corrupted, r.verified, (unsigned long long)r.worstBytes);
        if (r.corrupted) rc = 3;
      }
    }
    D.destroy();
    I.destroy();
    destroyInstance(inst);
    if (validate) std::printf("validation errors: %d\n", validationErrorCount());
    return validationErrorCount() ? 2 : rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
