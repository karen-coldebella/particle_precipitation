#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
conclusions_timeline.py
=======================
Timeline of the June 2015 storm (21-26 Jun) for the CONCLUSIONS slide: one lane
per region, from the magnetosphere down to the mesosphere, same style as
ozone_eep_scheme.py.

Lanes
  SYM-H                     OMNI 1-min (figures/symh_20150621_20150630.csv)
  Radiation belts           Van Allen Probe B inbound passes (vap_flux_vs_L.py)
  Over SAMA (820 km)        PROBA-V/EPT 500-600 keV, median flux in the SAMA core
                            per 6-h window / pre-storm mean (computed here), + CIMI peak
  Ionosphere                Esa at Cachoeira Paulista (digisonde, 24 Jun)
  Mesosphere O3             TIMED/SABER daily mean 60-80 km (O3_DAILY, edit below)

Output: figures/conclusions_timeline.pdf / .png  (drawn at its real size on the slide)
Usage:  python conclusions_timeline.py [--no-show]
"""

#%%
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ozone_eep_scheme import box, txt, C_TEXT, C_LIGHT, C_HEAD, C_LOSS_EC, C_LOSS_FC

#%%
# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = Path("figures")
SYMH_CSV = Path("figures/symh_20150621_20150630.csv")
T_START, T_END = datetime(2015, 6, 21), datetime(2015, 6, 26)

W, H = 31.0, 9.6                  # figure size (cm)
X0, X1 = 4.6, 30.6                # time axis (cm)
FS_LANE, FS_SUB, FS_NOTE = 11.0, 8.5, 9.0

SI = datetime(2015, 6, 21, 16, 45)        # 1st structure (sudden impulse)
SSC = datetime(2015, 6, 22, 18, 33)       # storm sudden commencement (SYM-H jump)
SYMH_MIN = datetime(2015, 6, 23, 4, 24)   # SYM-H minimum (-208 nT)

# Van Allen Probe B inbound passes (apogee -> perigee), colors as in the flux-vs-L figure
PASSES = (
    (datetime(2015, 6, 21, 5, 5), datetime(2015, 6, 21, 9, 36), "#1f4e9c", "deep slot"),
    (datetime(2015, 6, 22, 8, 10), datetime(2015, 6, 22, 12, 41), "#c0392b", "deep slot"),
    (datetime(2015, 6, 23, 2, 14), datetime(2015, 6, 23, 6, 45), "#1e8449", "slot filled\nL ≈ 3–4.5"),
    (datetime(2015, 6, 24, 5, 19), datetime(2015, 6, 24, 9, 50), "#7d3c98", "reaches L ≈ 2.5\n+ hiss (EMFISIS)"),
    (datetime(2015, 6, 25, 8, 24), datetime(2015, 6, 25, 12, 55), "#000000", "still enhanced"),
)

CIMI_PEAK = datetime(2015, 6, 24, 4, 0)   # t = 76 h (t0 = 21 Jun 00 UT)

ESA = ((datetime(2015, 6, 24, 6, 30), datetime(2015, 6, 24, 7, 20)),
       (datetime(2015, 6, 24, 21, 0), datetime(2015, 6, 24, 21, 50)))

# SABER daily mean total O3 mixing ratio, 60-80 km (x 1e-5).
# READ FROM THE FIGURE (panel c of slide 11): replace with the real values.
O3_DAILY = {datetime(2015, 6, 21): 4.15, datetime(2015, 6, 22): 3.68,
            datetime(2015, 6, 23): 3.00, datetime(2015, 6, 24): 3.93}

# PROBA-V: SAMA core box and pre-storm reference period
SAMA_CORE = (-70.0, -20.0, -35.0, -10.0)          # lon_min, lon_max, lat_min, lat_max
PRESTORM = (datetime(2015, 6, 20), datetime(2015, 6, 22, 18))

C_MAIN = "#f6d5d1"                                # main-phase shading
C_LANE = ("#f4f6fb", "white")


#%%
# =============================================================================
# DATA
# =============================================================================
def symh():
    s = pd.read_csv(SYMH_CSV, parse_dates=["time"]).set_index("time")["SYM_H"]
    return s[T_START:T_END].resample("10min").mean()


def probav_ratio():
    """Median 500-600 keV flux in the SAMA core per 6-h window / pre-storm mean."""
    import probav_pitch_maps as pm
    d = pm.load(pm.Config(), PRESTORM[0], T_END)
    x0, x1, y0, y1 = SAMA_CORE
    d = d[(d.lon >= x0) & (d.lon <= x1) & (d.lat >= y0) & (d.lat <= y1)]
    g = d.set_index("time")["flux"]
    ref = g[PRESTORM[0]:PRESTORM[1]].resample("6h").median().mean()
    r = g.resample("6h").median().dropna() / ref
    r.index = r.index + timedelta(hours=3)            # window center
    return r[T_START:T_END]


#%%
# =============================================================================
# FIGURE
# =============================================================================
def xt(t):
    return X0 + (X1 - X0) * (t - T_START).total_seconds() / (T_END - T_START).total_seconds()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-show", action="store_true")
    a, _ = ap.parse_known_args()

    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # lanes: (name, sub, y_bottom, height)
    lanes = [("SYM-H", "OMNI", 6.75, 2.15),
             ("Radiation belts", "Van Allen Probe B (MagEIS)", 5.15, 1.6),
             ("Over the SAMA", "PROBA-V 820 km, CIMI", 3.35, 1.8),
             ("Ionosphere", "Cachoeira Paulista", 2.35, 1.0),
             ("Mesosphere O$_3$", "SABER 60–80 km", 0.95, 1.4)]
    for i, (name, sub, yb, h) in enumerate(lanes):
        ax.add_patch(plt.Rectangle((0.2, yb), X1 - 0.2 + 0.2, h, fc=C_LANE[i % 2], ec="none", zorder=0))
        txt(ax, 0.4, yb + h / 2 + 0.2, name, fs=FS_LANE, ha="left", weight="bold")
        txt(ax, 0.4, yb + h / 2 - 0.25, sub, fs=FS_SUB, ha="left", c="0.35")
    top, bot = lanes[0][2] + lanes[0][3], lanes[-1][2]

    # storm phases
    ax.add_patch(plt.Rectangle((xt(SSC), bot), xt(SYMH_MIN) - xt(SSC), top - bot,
                               fc=C_MAIN, ec="none", alpha=0.6, zorder=0.5))
    for t, lab, ha in ((T_START + (SSC - T_START) / 2, "pre-storm", "center"),
                       (SSC + (SYMH_MIN - SSC) / 2, "main\nphase", "center"),
                       (SYMH_MIN + (T_END - SYMH_MIN) / 2, "recovery", "center")):
        txt(ax, xt(t), top + 0.32, lab, fs=FS_NOTE, c="0.3", ha=ha, style="italic", linespacing=0.95)
    for t in (SSC, SYMH_MIN):
        ax.plot([xt(t)] * 2, [bot, top], color="0.35", lw=0.9, ls="--", zorder=1)

    # time axis
    for k in range(6):
        t = T_START + timedelta(days=k)
        ax.plot([xt(t)] * 2, [bot - 0.12, bot], color="k", lw=1)
        if k < 5:
            txt(ax, xt(t + timedelta(hours=12)), bot - 0.38, f"{t:%d} Jun", fs=FS_NOTE + 0.5)
        for hh in (6, 12, 18):
            if k < 5:
                ax.plot([xt(t + timedelta(hours=hh))] * 2, [bot - 0.07, bot], color="k", lw=0.6)
    ax.plot([X0, X1], [bot, bot], color="k", lw=1)

    # --- SYM-H ------------------------------------------------------------
    yb, h = lanes[0][2], lanes[0][3]
    lo, hi = -290.0, 110.0
    ys = lambda v: yb + 0.1 + (h - 0.2) * (v - lo) / (hi - lo)   # noqa: E731
    s = symh()
    ax.plot([X0, X1], [ys(0)] * 2, color="0.6", lw=0.6)
    ax.plot([xt(t) for t in s.index], ys(s.to_numpy()), color="k", lw=1.2, zorder=3)
    txt(ax, xt(SI), ys(-75), "SI 21 Jun 16:45", fs=FS_SUB)
    ax.plot([xt(SI)], [ys(-22)], marker="^", color="k", ms=4)
    txt(ax, xt(SSC) - 0.12, ys(85), "SSC 18:33", fs=FS_SUB, ha="right")
    txt(ax, xt(SYMH_MIN) + 0.15, ys(-255), "min −208 nT (23 Jun 04:24)", fs=FS_SUB, ha="left")
    ax.plot([X0 - 0.08, X0], [ys(0)] * 2, color="k", lw=0.8)
    txt(ax, X0 - 0.12, ys(0), "0", fs=FS_SUB, ha="right")
    ax.plot([X0 - 0.08, X0], [ys(-200)] * 2, color="k", lw=0.8)
    txt(ax, X0 - 0.12, ys(-200), "−200", fs=FS_SUB, ha="right")

    # --- radiation belts --------------------------------------------------
    yb, h = lanes[1][2], lanes[1][3]
    for t0, t1, c, lab in PASSES:
        box(ax, xt(t0), yb + h - 0.55, xt(t1) - xt(t0), 0.32, c, r=0.08, z=3)
        bold = "filled" in lab or "2.5" in lab
        txt(ax, xt(t0 + (t1 - t0) / 2), yb + 0.5, lab, fs=FS_NOTE, c=c, linespacing=1.0,
            weight="bold" if bold else "normal",
            bbox=dict(fc="white", ec="none", pad=1.0))

    # --- over the SAMA ----------------------------------------------------
    yb, h = lanes[2][2], lanes[2][3]
    rmax = 3.0
    yr = lambda v: yb + 0.2 + (h - 0.45) * v / rmax              # noqa: E731
    try:
        r = probav_ratio()
        ax.plot([X0, X1], [yr(1)] * 2, color="0.6", lw=0.6, ls=":")
        txt(ax, X0 - 0.12, yr(1), "×1", fs=FS_SUB, ha="right")
        txt(ax, X0 - 0.12, yr(2.5), "×2.5", fs=FS_SUB, ha="right")
        ax.plot([X0 - 0.08, X0], [yr(2.5)] * 2, color="k", lw=0.8)
        ax.plot([xt(t) for t in r.index], yr(r.to_numpy()), color=C_HEAD, lw=1.4, zorder=2)
        ax.plot([xt(t) for t in r.index], yr(r.to_numpy()), "o", ms=4, color="#3b4f86", zorder=3)
        print("PROBA-V SAMA-core ratio (6-h windows):\n" + r.round(2).to_string())
        txt(ax, xt(datetime(2015, 6, 21, 2)), yr(2.45),
            "PROBA-V 500–600 keV, SAMA core (median / pre-storm):\n"
            "×2.5–2.7 from 23 Jun 12–18 UT, stays high",
            fs=FS_NOTE, c="#3b4f86", ha="left", linespacing=1.05)
    except Exception as e:                                      # noqa: BLE001
        print(f"PROBA-V not plotted: {e}")
    ax.plot([xt(CIMI_PEAK)], [yr(0.55)], marker="*", ms=13, color=C_LOSS_EC, zorder=4)
    txt(ax, xt(CIMI_PEAK) + 0.25, yr(0.55), "CIMI: strongest flux over SAMA (t = 76 h)",
        fs=FS_NOTE, c=C_LOSS_EC, ha="left")

    # --- ionosphere -------------------------------------------------------
    yb, h = lanes[3][2], lanes[3][3]
    for t0, t1 in ESA:
        w = max(xt(t1) - xt(t0), 0.12)
        box(ax, xt(t0), yb + 0.3, w, 0.4, C_LOSS_EC, r=0.05, z=3)
    txt(ax, xt(ESA[1][1]) + 0.25, yb + 0.5, "auroral-like Esa (24 Jun)", fs=FS_NOTE,
        c=C_LOSS_EC, ha="left", weight="bold")
    txt(ax, xt(ESA[1][1]) + 0.25, yb + 0.15, "06:30–07:20 and 21:00–21:50 UT", fs=FS_SUB,
        c=C_LOSS_EC, ha="left")

    # --- mesospheric ozone ------------------------------------------------
    yb, h = lanes[4][2], lanes[4][3]
    vmax = max(O3_DAILY.values())
    for day, v in O3_DAILY.items():
        c0, c1 = xt(day + timedelta(hours=5)), xt(day + timedelta(hours=19))
        low = v == min(O3_DAILY.values())
        hh = (h - 0.35) * v / vmax
        box(ax, c0, yb + 0.12, c1 - c0, hh, C_LOSS_FC if low else C_LIGHT,
            ec=C_LOSS_EC if low else "none", lw=1.2, r=0.06, z=2)
        if low:
            txt(ax, (c0 + c1) / 2, yb + 0.12 + hh / 2, "lowest", fs=FS_NOTE, c=C_LOSS_EC,
                weight="bold")
    txt(ax, xt(datetime(2015, 6, 25, 0)) + 0.3, yb + h / 2, "daily mean\n(slide 11, panel c)",
        fs=FS_SUB, c="0.35", ha="left", linespacing=1.0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = OUTPUT_DIR / f"conclusions_timeline.{ext}"
        fig.savefig(p, dpi=300, transparent=True)
        print(f"saved: {p.resolve()}")
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
