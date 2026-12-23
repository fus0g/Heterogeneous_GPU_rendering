#!/usr/bin/env python3
"""Image quality against a 16-sample native-resolution reference (RQ4), plus a
check that the hand-off does not alter pixels."""
import argparse, csv, shutil, subprocess
from pathlib import Path

import numpy as np

from common import BASE, BIN, RESULTS, args_for

FRAMES = [0, 60, 120, 180, 240]


def load_ppm(path):
    with open(path, "rb") as f:
        assert f.readline() == b"P6\n"
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), np.uint8).reshape(h, w, 3)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def ssim(a, b):
    """Wang et al. (2004): 11x11 Gaussian window, sigma 1.5, on BT.601 luma."""
    x = np.arange(-5, 6)
    g = np.exp(-(x**2) / (2 * 1.5**2))
    g /= g.sum()

    def blur(img):  # separable, 'valid' region only
        t = sum(g[i] * img[i:img.shape[0] - 10 + i, :] for i in range(11))
        return sum(g[i] * t[:, i:t.shape[1] - 10 + i] for i in range(11))

    luma = np.array([0.299, 0.587, 0.114])
    a, b = a @ luma, b @ luma
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = blur(a), blur(b)
    va, vb = blur(a * a) - ma**2, blur(b * b) - mb**2
    cov = blur(a * b) - ma * mb
    return float(np.mean(((2 * ma * mb + c1) * (2 * cov + c2)) /
                         ((ma**2 + mb**2 + c1) * (va + vb + c2))))


def render(out, **over):
    aa = over.pop("aa", 2)
    extra = over.pop("extra", ())
    c = dict(BASE, **over)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(BIN), *args_for(c), "--aa", str(aa), *extra, "--frames", str(FRAMES[-1] + 1),
                    "--warmup", "0", "--dump", str(out), "--dump-frames",
                    ",".join(map(str, FRAMES))], check=True, capture_output=True)
    return {f: load_ppm(out / f"frame_{f}.ppm") for f in FRAMES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep every dumped frame")
    a = ap.parse_args()
    work = RESULTS / "frames"
    rows, integrity = [], []
    for res in ["1920x1080", "2560x1440", "3840x2160"]:
        print(res, flush=True)
        ref = render(work / f"{res}_ref", mode="native", output=res, aa=4)
        native = render(work / f"{res}_native", mode="native", output=res)
        scales = [1.3, 1.5, 1.7, 2.0]
        variants = [("native 4 spp", 1.0, native)]
        for s in scales:
            tag = work / f"{res}_s{s}"
            imgs = {}
            for label, over in [
                ("bilinear D-GPU", dict(mode="local", upscaler="bilinear")),
                ("bilinear I-GPU", dict(mode="offload", upscaler="bilinear")),
                ("FSR1 D-GPU", dict(mode="local")),
                ("FSR1 I-GPU", dict(mode="offload")),
                ("FSR1 I-GPU fp16", dict(mode="offload", fp16=1)),
                ("FSR1 D-GPU, presented", dict(mode="local-present")),
                ("FSR1 I-GPU, staging", dict(mode="offload", transfer="staging")),
                ("FSR1 I-GPU, pipelined", dict(mode="offload", inflight=3)),
            ]:
                safe = label.replace(" ", "_").replace(",", "")
                imgs[label] = render(tag / safe, output=res, scale=s, **over)
                variants.append((label, s, imgs[label]))
            for what, x, y in [
                ("D-GPU output vs same frame after copy to I-GPU", "FSR1 D-GPU",
                 "FSR1 D-GPU, presented"),
                ("I-GPU FSR1: host pointer vs staging", "FSR1 I-GPU", "FSR1 I-GPU, staging"),
                ("I-GPU FSR1: synchronous vs pipelined", "FSR1 I-GPU", "FSR1 I-GPU, pipelined"),
                ("FSR1: D-GPU vs I-GPU", "FSR1 D-GPU", "FSR1 I-GPU"),
                ("bilinear: D-GPU vs I-GPU", "bilinear D-GPU", "bilinear I-GPU"),
            ]:
                diff = [np.abs(imgs[x][f].astype(int) - imgs[y][f].astype(int)) for f in FRAMES]
                integrity.append([res, s, what, max(int(d.max()) for d in diff),
                                  float(np.mean([(d > 0).mean() for d in diff])),
                                  min(psnr(imgs[x][f], imgs[y][f]) for f in FRAMES)])
        if res == "2560x1440":  # RCAS strength sweep at the base case
            for sharp in ("0.0", "1.0", "2.0"):
                label = f"FSR1 sharpness {sharp}"
                variants.append((label, 1.5, render(work / f"{res}_sh{sharp}", output=res,
                                                    extra=("--sharpness", sharp))))
        for label, s, imgs in variants:
            for f in FRAMES:
                rows.append([res, s, label, f, psnr(ref[f], imgs[f]), ssim(ref[f], imgs[f])])
        if res == "2560x1440":  # keep a few frames for the paper's figure
            keep = RESULTS / "figure_frames"
            keep.mkdir(parents=True, exist_ok=True)
            for src, dst in [("ref", "reference"), ("s1.5/bilinear_I-GPU", "bilinear"),
                             ("s1.5/FSR1_D-GPU", "fsr1_dgpu"), ("s1.5/FSR1_I-GPU", "fsr1_igpu")]:
                p = work / (f"{res}_{src}")
                shutil.copy(p / "frame_120.ppm", keep / f"{dst}.ppm")
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    for name, head, data in [
        ("quality.csv", ["output", "scale", "variant", "frame", "psnr_db", "ssim"], rows),
        ("integrity.csv", ["output", "scale", "comparison", "max_abs_diff",
                           "fraction_differing", "min_psnr_db"], integrity),
    ]:
        with open(RESULTS / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(data)


if __name__ == "__main__":
    main()
