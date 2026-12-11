"""Render the README assets: banner and scenario gallery (light and dark) plus every report figure.

    python scripts/make_assets.py

The gallery and banner use a synthetic, license-free test chart (Siemens star, colour patches,
line pairs, grey ramp); benchmark frames themselves come from PASCAL VOC2007.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from scenecalib.data import REPO_ROOT
from scenecalib.report import mpl_theme, write_report
from scenecalib.scenarios import (CALIBRATION_CONDITIONS, CONDITION_GROUP, DEGRADATIONS, GROUP_LABEL, GROUPS,
                                  TEST_CONDITIONS, condition_code, degrade)

# Published sRGB values of the 24 ColorChecker patches, row-major.
COLORCHECKER = [(115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
                (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
                (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
                (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52)]


def test_chart(h=320, w=480):
    """Synthetic test chart (returned as BGR uint8, like a frame read by OpenCV)."""
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = np.repeat((1 - t) * np.array([178, 205, 228], np.float32) + t * np.array([96, 102, 110], np.float32), w, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx, radius = 0.40 * h, 0.25 * w, 0.29 * h
    angle, dist = np.arctan2(yy - cy, xx - cx), np.hypot(yy - cy, xx - cx)
    spokes = np.floor(angle / (2 * np.pi / 48)) % 2 == 0
    img[(dist <= radius) & spokes] = 236
    img[(dist <= radius) & ~spokes] = 24
    x0, x1, y0, y1 = 0.52 * w, 0.96 * w, 0.08 * h, 0.60 * h
    pw, ph = (x1 - x0) / 6, (y1 - y0) / 4
    for k, rgb in enumerate(COLORCHECKER):
        r, c = divmod(k, 6)
        img[int(y0 + r * ph + 2):int(y0 + (r + 1) * ph - 2), int(x0 + c * pw + 2):int(x0 + (c + 1) * pw - 2)] = rgb
    ly0, ly1, x = int(0.65 * h), int(0.71 * h), int(0.52 * w)
    for period in (10, 8, 6, 4, 3, 2):
        for _ in range(3):
            if x + period > 0.96 * w:
                break
            img[ly0:ly1, x:x + period // 2 or 1] = 20
            img[ly0:ly1, x + (period // 2 or 1):x + period] = 235
            x += period
        x += 6
    gy0, gy1, gx0, gx1 = int(0.77 * h), int(0.87 * h), int(0.05 * w), int(0.95 * w)
    img[gy0:gy1, gx0:gx1] = np.linspace(0, 255, gx1 - gx0, dtype=np.float32)[None, :, None]
    bgr = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8)[..., ::-1])
    cv2.putText(bgr, "SceneCalib", (int(0.05 * w), int(0.955 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.0011 * w,
                (245, 245, 245), max(1, w // 400), cv2.LINE_AA)
    return bgr


def banner(out: Path, theme: str):
    plt, t = mpl_theme(theme)
    page = "#0d1117" if theme == "dark" else "#ffffff"
    fig = plt.figure(figsize=(12, 3.1))
    fig.patch.set_facecolor(page)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor(page)
    ax.axis("off")
    ax.text(0.55, 2.08, "SceneCalib", fontsize=46, fontweight="bold", color=t["ink"], va="center", ha="left")
    ax.plot([0.62, 1.95], [1.50, 1.50], color=t["series"][0], lw=4, solid_capstyle="round")
    ax.text(0.57, 1.10, "Which N frames should calibrate your INT8 detector?", fontsize=15.5, color=t["ink"],
            va="center")
    ax.text(0.58, 0.64, "Scenario-stratified PTQ calibration benchmark  ·  ONNX Runtime INT8  ·  15 test conditions",
            fontsize=9.8, color=t["ink2"], va="center")
    chart = test_chart(160, 240)
    for k, c in enumerate(CALIBRATION_CONDITIONS):
        col, row = k % 3, k // 3
        x0, y0 = 7.70 + col * 1.42, 1.66 - row * 1.30
        ax.imshow(degrade(chart, "banner", c)[..., ::-1], extent=(x0, x0 + 1.28, y0, y0 + 0.853), aspect="auto",
                  interpolation="lanczos", zorder=2)
        ax.add_patch(plt.Rectangle((x0, y0), 1.28, 0.853, fill=False, ec=t["axis"], lw=0.8, zorder=3))
        name = "Clean" if c == "clean" else DEGRADATIONS[c.split("@")[0]]["name"]
        ax.text(x0, y0 + 0.90, f"{condition_code(c)} · {name}", fontsize=7.6, color=t["ink2"], va="bottom")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.1)
    fig.savefig(out / ("banner.png" if theme == "light" else f"banner-{theme}.png"), dpi=200, facecolor=page)
    plt.close(fig)


def gallery(out: Path, theme: str):
    plt, t = mpl_theme(theme)
    chart = test_chart(240, 360)
    group_color = {g: t["series"][k] for k, g in enumerate(GROUPS)}
    fig, axs = plt.subplots(3, 5, figsize=(10.6, 5.3))
    for ax, c in zip(axs.flat, TEST_CONDITIONS):
        g = CONDITION_GROUP[c]
        ax.imshow(degrade(chart, "gallery", c)[..., ::-1], interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(group_color[g])
            spine.set_linewidth(2.4)
        ax.set_title(condition_code(c), loc="left", fontsize=9, fontweight="bold", color=t["ink"], pad=4)
        ax.text(1.0, 1.035, GROUP_LABEL[g], transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2,
                color=t["ink2"])
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=group_color[g], label=GROUP_LABEL[g]) for g in GROUPS]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), labelcolor=t["ink2"],
               fontsize=8.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.3, w_pad=0.7)
    name = "scenario_gallery.jpg" if theme == "light" else f"scenario_gallery-{theme}.jpg"
    fig.savefig(out / name, bbox_inches="tight", dpi=170, pil_kwargs={"quality": 90})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(REPO_ROOT / "assets"))
    parser.add_argument("--readme", default=str(REPO_ROOT / "README.md"))
    a = parser.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    banner(out, "light")
    gallery(out, "light")
    write_report(readme=a.readme, figures=out)
    print(f"assets written to {out}")


if __name__ == "__main__":
    main()
