#pragma once
#include <string>

struct SuiteOptions {
  bool quick = false;       // short smoke test
  bool allowBattery = false;
  bool noPause = false;     // do not wait for Enter at the end
  bool assumeYes = false;   // do not wait for Enter at the start
  int reps = 0;             // 0 = default (5, or 1 with --quick)
  int cooldown = -1;        // seconds between runs, -1 = default
  std::string outDir;
};

int runSuite(const SuiteOptions& o);
