#!/usr/bin/env python3
"""Run the experiment matrix: one factor varied at a time around a base case.

Each repetition is a complete, independently shuffled pass over all
configurations, so slow drift (thermals, clocks) is spread across conditions.
"""
import argparse, csv, json, platform, random, subprocess, threading, time
from pathlib import Path

from common import BASE, BIN, KEYS, RESULTS, args_for, name_for

# (mode, inflight)
SYNC_PIPE = [("local", 1), ("local", 3), ("local-present", 1), ("local-present", 3),
             ("offload", 1), ("offload", 3)]


def matrix():
    out = {}

    def add(conds, **over):
        for mode, k in conds:
            c = dict(BASE, mode=mode, inflight=k, **over)
            out[name_for(c)] = c

    for res in ["1920x1080", "2560x1440", "3840x2160"]:
        add(SYNC_PIPE + [("offload", 2), ("native", 1), ("native", 3)], output=res)
        add([("local-present", 1), ("local-present", 3), ("offload", 1), ("offload", 3)],
            output=res, transfer="staging")
    for scale in [1.3, 1.7, 2.0]:
        add(SYNC_PIPE, scale=scale)
    for shadow in [2, 16, 32]:  # scene is ~3x heavier than before: keep the top end affordable
        add(SYNC_PIPE, shadow=shadow)
    add(SYNC_PIPE, upscaler="bilinear")
    for res in ["2560x1440", "3840x2160"]:
        add(SYNC_PIPE, fp16=1, output=res)
    return list(out.values())


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def intel_freq_file():
    for p in Path("/sys/class/drm").glob("card?/gt_act_freq_mhz"):
        return p
    return None


class ClockSampler(threading.Thread):
    """Samples both GPUs' clocks (and D-GPU power/temperature) during one run."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.rows = []
        self.ifreq = intel_freq_file()

    def run(self):
        p = None
        try:
            p = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits", "-lms", "200"],
                stdout=subprocess.PIPE, text=True)
            for line in p.stdout:
                try:
                    d = [float(x) for x in line.split(",")]
                except ValueError:
                    continue
                i = float(read(self.ifreq) or "nan") if self.ifreq else float("nan")
                self.rows.append(d + [i])
                if self.stop_flag.is_set():
                    break
        except OSError:
            pass
        finally:
            if p:
                p.kill()
                p.wait()

    def summary(self):
        if not self.rows:
            return ["", "", "", ""]
        cols = list(zip(*self.rows))
        med = lambda v: sorted(v)[len(v) // 2]
        return [med(c) for c in cols]


def on_battery():
    """True if the machine has a mains adapter and none of them is online."""
    states = [read(p / "online") for p in Path("/sys/class/power_supply").glob("*")
              if read(p / "type") == "Mains"]
    return bool(states) and "1" not in states


def pkg_temp_file():
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        if read(z / "type") == "x86_pkg_temp":
            return z / "temp"
    return None


def temps(pkg):
    """(D-GPU, CPU package) temperature in degrees C; nan if unavailable."""
    try:
        g = float(sh("nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"))
    except ValueError:
        g = float("nan")
    p = float(read(pkg) or "nan") / 1000 if pkg else float("nan")
    return g, p


def cool_down(pkg, gpu_max, pkg_max, timeout=120):
    """Wait until both sensors are at or below their thresholds, so every run
    starts from a similar thermal state. Returns the starting temperatures and
    the seconds waited."""
    t0 = time.time()
    while True:
        g, p = temps(pkg)
        ok = not (g > gpu_max) and not (p > pkg_max)
        if ok or time.time() - t0 > timeout:
            return g, p, time.time() - t0
        time.sleep(1)


def igpu_busy(seconds=1.0):
    """Share of samples, over `seconds` while nothing of ours runs, in which the
    I-GPU is clocked up: a sign that another program is using it."""
    f = intel_freq_file()
    if not f:
        return float("nan")
    n = busy = 0
    end = time.time() + seconds
    while time.time() < end:
        busy += float(read(f) or 0) > 0
        n += 1
        time.sleep(0.05)
    return busy / n


def power_saving():
    """Name of the power-saving setting in force, or "" if none."""
    prof = read("/sys/firmware/acpi/platform_profile")
    if prof in ("low-power", "quiet"):
        return f"platform profile '{prof}'"
    tuned = sh("tuned-adm", "active").rsplit(":", 1)[-1].strip()
    if "powersave" in tuned or "battery" in tuned:
        return f"tuned profile '{tuned}'"
    return ""


def system_info():
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo")
                if l.startswith("model name")), "")
    return {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "cpu": cpu,
        "os": platform.freedesktop_os_release().get("PRETTY_NAME", ""),
        "kernel": platform.release(),
        "on_ac": [read(p) for p in Path("/sys/class/power_supply").glob("A*/online")],
        "cpu_governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "power_profile": read("/sys/firmware/acpi/platform_profile"),
        "tuned": sh("tuned-adm", "active"),
        "nvidia": sh("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "probe": sh(str(BIN), "--probe"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=90)
    ap.add_argument("--seed", type=int, default=516)
    ap.add_argument("--out", type=Path, default=RESULTS / "raw")
    ap.add_argument("--cooldown", type=float, default=2.0,
                    help="minimum pause between runs, seconds")
    ap.add_argument("--only-reps", type=int, nargs="+",
                    help="run only these repetitions (same order as a full run)")
    ap.add_argument("--only-orders", type=int, nargs="+",
                    help="with --only-reps: run only these positions of the full run's order")
    ap.add_argument("--gpu-start-c", type=float, default=50,
                    help="each run starts only once the D-GPU is at or below this")
    ap.add_argument("--pkg-start-c", type=float, default=55,
                    help="each run starts only once the CPU package is at or below this")
    ap.add_argument("--allow-battery", action="store_true",
                    help="run on battery anyway (not comparable with AC runs)")
    a = ap.parse_args()
    if on_battery() and not a.allow_battery:
        raise SystemExit("on battery power: plug in and select a performance power mode "
                         "(or pass --allow-battery)")
    if power_saving() and not a.allow_battery:
        raise SystemExit(f"power saving is on ({power_saving()}): switch to a performance "
                         "power mode first (or pass --allow-battery)")
    a.out.mkdir(parents=True, exist_ok=True)
    configs = matrix()
    info = system_info()
    info.update(reps=a.reps, frames=a.frames, warmup=a.warmup, seed=a.seed,
                configs=len(configs), cooldown=a.cooldown, gpu_start_c=a.gpu_start_c,
                pkg_start_c=a.pkg_start_c)
    (a.out / "system.json").write_text(json.dumps(info, indent=2))

    rng = random.Random(a.seed)
    total = a.reps * len(configs)
    if a.only_reps is not None:
        total = len(a.only_reps) * len(configs) + len(a.only_orders or [])
    done = 0
    with open(a.out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(KEYS + ["rep", "order", "file", "status", "dgpu_mhz", "dgpu_w",
                           "dgpu_c", "igpu_mhz", "start_gpu_c", "start_pkg_c", "waited_s",
                           "igpu_busy_before"])
        pkg = pkg_temp_file()
        for rep in range(a.reps):
            order = configs[:]
            rng.shuffle(order)
            for c in order:
                pos = rep * len(configs) + order.index(c) + 1  # position in a full run
                if a.only_reps is not None and rep not in a.only_reps and not (
                        a.only_orders and pos in a.only_orders):
                    continue
                if on_battery() and not a.allow_battery:
                    raise SystemExit("AC power lost: stopping; restart the run on AC")
                time.sleep(a.cooldown)
                start = cool_down(pkg, a.gpu_start_c, a.pkg_start_c)
                busy = igpu_busy()
                fn = f"{name_for(c)}_r{rep}.csv"
                sampler = ClockSampler()
                sampler.start()
                r = subprocess.run(
                    [str(BIN), *args_for(c), "--frames", str(a.frames), "--warmup",
                     str(a.warmup), "--csv", str(a.out / fn)],
                    capture_output=True, text=True, timeout=600)
                sampler.stop_flag.set()
                sampler.join(timeout=5)
                status = "ok" if r.returncode == 0 else r.stderr.strip()
                done += 1
                w.writerow([c[k] for k in KEYS] + [rep, pos, fn, status] + sampler.summary()
                           + [f"{x:.1f}" for x in start] + [f"{busy:.2f}"])
                f.flush()
                print(f"[{done}/{total}] {name_for(c)} r{rep} {status} "
                      f"(start {start[0]:.0f}C/{start[1]:.0f}C, waited {start[2]:.0f}s, "
                      f"I-GPU busy {busy:.0%})",
                      flush=True)


if __name__ == "__main__":
    main()
