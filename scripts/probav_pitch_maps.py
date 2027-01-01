#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probav_pitch_maps.py
====================
World maps of the PROBA-V/EPT electron flux (500-600 keV, channel e-fl-00) at
several times (columns), in the same layout as the CIMI figure.  One row per
band of LOCAL pitch angle in PA_BANDS (one colorbar per row); a band with no
limits (None, None) uses all samples and its title shows the PA range present.

How a map is made
-----------------
PROBA-V is a single satellite in low orbit (~820 km, ~101 min period): at one
instant it is at one point.  The map of time t is therefore built from all the
samples inside the window [t - WINDOW_H/2, t + WINDOW_H/2] whose local pitch
angle is inside the band of that row, binned on a GRID_DLAT x GRID_DLON lat/lon
grid (median of the samples in each cell).  Grey = no sample in the cell (no
orbit passed there with that pitch angle inside the window).

Pitch angle
-----------
'Pitch' of the L1d file = measured local pitch angle of the EPT look direction,
folded to 0-90 deg.  The EPT looks in a FIXED direction of the spacecraft, so
the pitch angle it sees depends on where it is: in June 2015 it only covers
~60-90 deg (none near 40 deg).  ~85-90 deg is seen almost everywhere; the lowest
values (60-75 deg) only at low and southern latitudes.  The bands are set in
PA_BANDS.

Flux
----
Samples with negative flux (filtered out by the processing) or e-Chi2 >= CHI2_MAX
are dropped.  Zero flux is a valid measurement (no counts) and is kept: cells
whose median is below the colorbar minimum get the lowest color, as in CIMI.
UNITS_PER_KEV = True converts 1/(MeV s sr cm2) -> 1/(keV s sr cm2) (CIMI units).

Usage
-----
    python probav_pitch_maps.py
    python probav_pitch_maps.py --no-show

Required packages: numpy, pandas, matplotlib, cartopy.  All times are UTC.
"""

#%%
# =============================================================================
# SECTION 0 - IMPORTS
# =============================================================================
import argparse
import gzip
import io
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from probav_download import get_file


#%%
# =============================================================================
# SECTION 1 - CONFIGURATION  (edit here)
# =============================================================================
# Times of the columns, in hours after T0 (the start of the CIMI run).
T0 = datetime(2015, 6, 21, 0, 0)            # t = 0 of the CIMI run
TIMES_H = (36.0, 76.0, 108.0)

# Rows: (label, min local PA, max local PA, colorbar limits (vmin, vmax) or None = auto)
# min/max PA = None -> no pitch-angle restriction (all samples); the title then shows
# the range of local PA actually present in the data of that panel.
# PROBA-V/EPT only sees ~60-90 deg: 40 deg is not available.
PA_BANDS = (
    ("all", None, None, None),
)
# Two-row version (one row per pitch-angle band):
# PA_BANDS = (
#     ("60-75", 60.0, 75.0, None),
#     ("84-90", 84.0, 90.0, None),
# )

# Dashed box drawn on every map (lon_min, lon_max, lat_min, lat_max); None = no box
BOX = (-80.0, 0.0, -50.0, -10.0)


@dataclass
class Config:
    PROBAV_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/PROBAV_EPT"
    CHANNEL: str = "e-fl-00"                # 500-600 keV
    CHANNEL_LABEL: str = "500-600 keV"
    UNITS_PER_KEV: bool = True              # True: #/s/cm2/keV/sr (CIMI); False: per MeV

    # ---- map building -------------------------------------------------------
    WINDOW_H: float = 24.0                  # hours of data around each time (centered)
    GRID_DLAT: float = 4.0                  # deg
    GRID_DLON: float = 8.0                  # deg
    MIN_SAMPLES: int = 3                    # cells with fewer samples are left grey
    # In 24 h the PROBA-V tracks are ~25 deg apart in longitude, so the map is made
    # of stripes.  Empty cells BETWEEN two measured cells of the same latitude row
    # are filled by linear interpolation (in log10 flux) when the gap is at most
    # FILL_MAX_DLON degrees.  0 = no filling (only measured cells are shown).
    FILL_MAX_DLON: float = 24.0
    STAT: str = "median"                    # "median" or "mean" of the samples in a cell
    CHI2_MAX: Optional[float] = 10.0        # e-Chi2 >= this -> dropped (None = no cut)
    LAT_LIMIT: float = 84.0                 # map latitude range +/- this

    # ---- color --------------------------------------------------------------
    CMAP: str = "viridis"
    NODATA_COLOR: str = "0.85"
    AUTO_PCT: tuple = (5.0, 99.5)           # automatic colorbar limits (percentiles of cells)

    # ---- figure -------------------------------------------------------------
    FONT_SIZE: float = 13.0
    FIG_W: float = 20.0
    ROW_H: float = 4.2                      # figure height per row (inches)
    BOX_STYLE: tuple = (("color", "w"), ("ls", "--"), ("lw", 1.8))
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    DPI: int = 200
    SHOW: bool = True


#%%
# =============================================================================
# SECTION 2 - READ PROBA-V/EPT L1d FILES
# =============================================================================
def day_file(cfg, day):
    base = Path(cfg.PROBAV_DIR).expanduser()
    name = f"PROBAV_EPT_{day:%Y%m%d}_L1d.dat"
    for folder in (base / f"{day:%Y%m}", base):
        for cand in (folder / (name + ".gz"), folder / name):
            if cand.exists() and cand.stat().st_size > 0:
                return cand
    return get_file(day)        # Google Drive, or download from the ESA portal


def read_day(path, cfg):
    """One L1d file -> DataFrame(time, flux, chi2, pa, lon, lat)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    hdr = next((i for i, ln in enumerate(lines[:200]) if "e-fl-00" in ln.split()), None)
    if hdr is None:
        raise ValueError(f"{path}: no header line with 'e-fl-00'.")
    names = lines[hdr].replace("#", " ").split()
    cols = ["Y", "M", "D", "H", "MI", "S", "mS", cfg.CHANNEL, "e-Chi2", "Pitch", "Long", "Lat"]
    d = pd.read_csv(io.StringIO("\n".join(lines[hdr + 1:])), sep=r"\s+", header=None,
                    names=names, usecols=cols, comment="#")
    t = pd.to_datetime(pd.DataFrame({"year": d["Y"], "month": d["M"], "day": d["D"],
                                     "hour": d["H"], "minute": d["MI"], "second": d["S"]}))
    t = t + pd.to_timedelta(d["mS"], unit="ms")
    p = d["Pitch"].to_numpy(float)
    p = np.where((p >= 0) & (p <= 180), p, np.nan)
    return pd.DataFrame({"time": t, "flux": d[cfg.CHANNEL].astype(float),
                         "chi2": d["e-Chi2"].astype(float),
                         "pa": np.where(p > 90, 180 - p, p),            # fold to 0-90 deg
                         "lon": ((d["Long"].astype(float) + 180) % 360) - 180,
                         "lat": d["Lat"].astype(float)})


def load(cfg, start, end):
    frames = []
    day = datetime(start.year, start.month, start.day)
    while day < end:
        path = day_file(cfg, day)
        if path is not None:
            frames.append(read_day(path, cfg))
        day += timedelta(days=1)
    if not frames:
        raise RuntimeError(f"No PROBA-V file read from {cfg.PROBAV_DIR}.")
    d = pd.concat(frames, ignore_index=True)
    d = d[(d["time"] >= start) & (d["time"] < end)]
    n0 = len(d)
    d = d[d["flux"] >= 0]                                   # negative = filtered out
    if cfg.CHI2_MAX is not None:
        d = d[d["chi2"] < cfg.CHI2_MAX]
    if cfg.UNITS_PER_KEV:
        d = d.assign(flux=d["flux"] / 1000.0)
    print(f"  {n0} samples read, {len(d)} kept (flux >= 0, chi2 < {cfg.CHI2_MAX}); "
          f"local PA {d['pa'].min():.1f}-{d['pa'].max():.1f} deg")
    return d


#%%
# =============================================================================
# SECTION 3 - GRID
# =============================================================================
def grid_map(d, cfg):
    """Median (or mean) flux per lat/lon cell; NaN where < MIN_SAMPLES samples."""
    lat_e = np.arange(-90, 90 + 1e-9, cfg.GRID_DLAT)
    lon_e = np.arange(-180, 180 + 1e-9, cfg.GRID_DLON)
    iy = np.clip(np.digitize(d["lat"], lat_e) - 1, 0, len(lat_e) - 2)
    ix = np.clip(np.digitize(d["lon"], lon_e) - 1, 0, len(lon_e) - 2)
    g = pd.DataFrame({"iy": iy, "ix": ix, "f": d["flux"].to_numpy()}).groupby(["iy", "ix"])["f"]
    val = g.median() if cfg.STAT == "median" else g.mean()
    cnt = g.size()
    Z = np.full((len(lat_e) - 1, len(lon_e) - 1), np.nan)
    ok = cnt >= cfg.MIN_SAMPLES
    idx = val[ok].index
    Z[idx.get_level_values(0), idx.get_level_values(1)] = val[ok].to_numpy()
    return lon_e, lat_e, fill_lon_gaps(Z, cfg), Z          # (filled map, measured cells only)


def fill_lon_gaps(Z, cfg):
    """Interpolate (log10 flux) across longitude gaps <= FILL_MAX_DLON, row by row (circular)."""
    if not cfg.FILL_MAX_DLON or cfg.FILL_MAX_DLON <= 0:
        return Z
    pos = Z[np.isfinite(Z) & (Z > 0)]
    floor = pos.min() if pos.size else 1e-6                 # zero flux ~ lowest measured flux
    max_gap = int(np.floor(cfg.FILL_MAX_DLON / cfg.GRID_DLON))   # empty cells allowed in a gap
    out = Z.copy()
    nlon = Z.shape[1]
    for i in range(Z.shape[0]):
        idx = np.where(np.isfinite(Z[i]))[0]
        if idx.size < 2 or max_gap < 1:
            continue
        lv = np.log10(np.maximum(Z[i, idx], floor))
        nxt = np.roll(np.arange(idx.size), -1)
        for a, b in zip(range(idx.size), nxt):
            ia, ib = idx[a], idx[b]
            gap = (ib - ia) % nlon - 1                      # empty cells between them
            if 1 <= gap <= max_gap:
                for k in range(1, gap + 1):
                    w = k / (gap + 1)
                    out[i, (ia + k) % nlon] = 10 ** ((1 - w) * lv[a] + w * lv[b])
    return out


#%%
# =============================================================================
# SECTION 4 - FIGURE
# =============================================================================
def make_figure(cfg, maps, limits, pa_used):
    fs = cfg.FONT_SIZE
    plt.rcParams.update({"font.size": fs, "axes.titlesize": fs, "xtick.labelsize": fs,
                         "ytick.labelsize": fs})
    nr, nc = len(PA_BANDS), len(TIMES_H)
    fig = plt.figure(figsize=(cfg.FIG_W, cfg.ROW_H * nr), layout="constrained")
    gs = fig.add_gridspec(nr, nc)
    unit = "keV" if cfg.UNITS_PER_KEV else "MeV"
    bars = []
    for r, (lab, lo, hi, _) in enumerate(PA_BANDS):
        vmin, vmax = limits[r]
        cmap = plt.get_cmap(cfg.CMAP).copy()
        cmap.set_under(cmap(0.0))                       # below vmin (incl. zero flux) = lowest color
        cmap.set_over(cmap(1.0))
        cmap.set_bad(cfg.NODATA_COLOR)
        norm = LogNorm(vmin, vmax, clip=False)
        row_axes = []
        for c, th in enumerate(TIMES_H):
            ax = fig.add_subplot(gs[r, c], projection=ccrs.PlateCarree())
            row_axes.append(ax)
            ax.set_extent([-180, 180, -cfg.LAT_LIMIT, cfg.LAT_LIMIT], crs=ccrs.PlateCarree())
            ax.set_facecolor(cfg.NODATA_COLOR)
            lon_e, lat_e, Z, _ = maps[(r, c)]
            Zp = np.where(Z <= 0, vmin * 1e-3, Z)           # zero flux -> "under" color
            pc = ax.pcolormesh(lon_e, lat_e, np.ma.masked_invalid(Zp), cmap=cmap, norm=norm,
                               transform=ccrs.PlateCarree(), shading="flat", rasterized=True)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="k")
            if BOX is not None:
                x0, x1, y0, y1 = BOX
                ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], transform=ccrs.PlateCarree(),
                        **dict(cfg.BOX_STYLE))
            gl = ax.gridlines(draw_labels=True, linewidth=0, xlocs=range(-180, 181, 60),
                              ylocs=range(-60, 61, 30))
            gl.top_labels = gl.right_labels = False
            gl.left_labels = c == 0
            gl.xlabel_style = gl.ylabel_style = {"size": fs}
            tc = T0 + timedelta(hours=th)
            if lo is None and hi is None:                   # no restriction: range in the data
                p0, p1 = pa_used[(r, c)]
                pa_txt = f"local PA {p0:.0f}–{p1:.0f}° (all)"
            else:
                pa_txt = f"local PA {lo if lo is not None else 0:g}–{hi if hi is not None else 90:g}°"
            ax.set_title(f"{pa_txt}, t = {th:.2f} h\n"
                         f"{tc:%d %b %H:%M} UT ± {cfg.WINDOW_H / 2:g} h")
        cb = fig.colorbar(pc, ax=row_axes, extend="neither", fraction=0.02, pad=0.01,
                          aspect=12)                    # same height as the maps
        cb.set_label(f"flux (#/s/cm$^2$/{unit}/sr)")
        bars.append((row_axes[0], cb))
    fig.suptitle(f"PROBA-V/EPT electrons {cfg.CHANNEL_LABEL}  (t = 0: {T0:%Y-%m-%d %H:%M} UT)")
    # the maps keep their aspect ratio, so they are shorter than their grid cell:
    # freeze the layout and give each colorbar the height of its row of maps
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ax, cb in bars:
        pm, pc = ax.get_position(), cb.ax.get_position()
        cb.ax.set_position([pc.x0, pm.y0, pc.width, pm.height])
    return fig


#%%
# =============================================================================
# SECTION 5 - MAIN
# =============================================================================
def parse_args(cfg):
    p = argparse.ArgumentParser(description="PROBA-V flux maps at two local pitch-angle bands")
    p.add_argument("--output", help="output file name")
    p.add_argument("--no-show", action="store_true")
    a, _ = p.parse_known_args()                 # ignores extra args (Jupyter/Spyder)
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.no_show:
        cfg = replace(cfg, SHOW=False)
    return cfg


def main():
    cfg = parse_args(Config())
    half = timedelta(hours=cfg.WINDOW_H / 2.0)
    centers = [T0 + timedelta(hours=h) for h in TIMES_H]
    start, end = min(centers) - half, max(centers) + half
    print(f"PROBA-V {cfg.CHANNEL} ({cfg.CHANNEL_LABEL}) | {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UT")
    d = load(cfg, start, end)

    maps, limits, pa_used = {}, [], {}
    for r, (lab, lo, hi, lim) in enumerate(PA_BANDS):
        dr = d
        if lo is not None:
            dr = dr[dr["pa"] >= lo]
        if hi is not None:
            dr = dr[dr["pa"] <= hi]
        vals = []
        for c, tc in enumerate(centers):
            dw = dr[(dr["time"] >= tc - half) & (dr["time"] < tc + half)]
            maps[(r, c)] = grid_map(dw, cfg)
            pa = dw["pa"].dropna()
            pa_used[(r, c)] = (pa.min(), pa.max()) if len(pa) else (np.nan, np.nan)
            Z, Zm = maps[(r, c)][2], maps[(r, c)][3]
            print(f"  PA {lab} (used {pa_used[(r, c)][0]:.1f}-{pa_used[(r, c)][1]:.1f} deg), "
                  f"t = {TIMES_H[c]:g} h ({tc:%d/%m %H:%M}): "
                  f"{len(dw)} samples; grid cells measured {100 * np.isfinite(Zm).mean():.0f}%, "
                  f"after filling {100 * np.isfinite(Z).mean():.0f}%")
            vals.append(Zm[np.isfinite(Zm) & (Zm > 0)])           # limits from measured cells
        if lim is None:
            v = np.concatenate(vals)
            lim = tuple(np.percentile(v, cfg.AUTO_PCT)) if v.size else (1e-2, 1e3)
            lim = (10 ** np.floor(np.log10(lim[0])), 10 ** np.ceil(np.log10(lim[1])))
        limits.append(lim)
        print(f"    colorbar {lim[0]:g} - {lim[1]:g}")

    fig = make_figure(cfg, maps, limits, pa_used)
    out_dir = Path(cfg.OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "allPA" if all(b[1] is None and b[2] is None for b in PA_BANDS) else "pitch"
    path = out_dir / (cfg.OUTPUT or f"probav_{cfg.CHANNEL_LABEL.replace(' ', '')}_{tag}_maps_"
                                     f"{T0:%Y%m%d}.png")
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved successfully: {path.resolve()}")
    if cfg.SHOW:
        plt.show()
    return fig


if __name__ == "__main__":
    main()

# %%
