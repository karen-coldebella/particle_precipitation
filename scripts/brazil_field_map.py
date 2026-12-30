#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
brazil_field_map.py
===================
Regional "zoom" of global_field_map.py over Brazil / South America:

    * total geomagnetic field intensity F (nT), IGRF, filled contours + labeled
      iso-intensity lines (same colormap as the global map)
    * magnetic (dip) equator: inclination I = 0, i.e. vertical component Bu = 0
    * minimum of F in the region (centre of the South Atlantic Anomaly)
    * Cachoeira Paulista (SP) marked, with its latitude / longitude
    * latitude / longitude grid with labels

Usage
-----
    python brazil_field_map.py
    python brazil_field_map.py --date 2015-06-24 --no-show

Required packages: numpy, matplotlib, cartopy, ppigrf.
"""

#%%

import argparse
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class Config:
    DATE: datetime = datetime(2015, 6, 24)  # IGRF epoch (same storm as the other figures)
    MAP_ALT_KM: float = 0.0                 # altitude of the map surface

    # region (deg): lon_min, lon_max, lat_min, lat_max
    EXTENT: tuple = (-85.0, -25.0, -45.0, 12.0)
    GRID_STEP_DEG: float = 0.25             # resolution of the IGRF grid
    TICK_STEP_DEG: float = 10.0             # lat/lon labels every ... deg

    CMAP: str = "viridis"                   # same as global_field_map.py
    B_STEP: float = 500.0                   # filled-contour step (nT); range = data in the map
    B_LINES: tuple = tuple(range(20000, 40001, 1000))   # labeled lines (nT)

    # site
    SITE_NAME: str = "Cachoeira Paulista"
    SITE_LAT: float = -22.68                # deg (INPE, Cachoeira Paulista - SP)
    SITE_LON: float = -45.00                # deg

    MARK_SAA_MIN: bool = True               # mark the minimum of F (SAA centre)

    FONT_SIZE: float = 17.0
    FIG_W: float = 10.0
    FIG_H: float = 9.0
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    DPI: int = 200
    SHOW: bool = True


# =============================================================================
# FIELD
# =============================================================================
def igrf_grid(cfg):
    """lon2d, lat2d, F, inclination I (deg) from IGRF on the map region."""
    import ppigrf
    lo0, lo1, la0, la1 = cfg.EXTENT
    pad = 2.0
    lons = np.arange(lo0 - pad, lo1 + pad + 1e-6, cfg.GRID_STEP_DEG)
    lats = np.arange(la0 - pad, la1 + pad + 1e-6, cfg.GRID_STEP_DEG)
    lon2d, lat2d = np.meshgrid(lons, lats)
    Be, Bn, Bu = (np.asarray(c).squeeze() for c in
                  ppigrf.igrf(lon2d, lat2d, cfg.MAP_ALT_KM, cfg.DATE))
    F = np.sqrt(Be ** 2 + Bn ** 2 + Bu ** 2)
    incl = np.degrees(np.arctan2(-Bu, np.hypot(Be, Bn)))     # positive = field points down
    return lon2d, lat2d, F, incl


def fmt_lat(v):
    return f"{abs(v):.2f}°{'S' if v < 0 else 'N'}"


def fmt_lon(v):
    return f"{abs(v):.2f}°{'W' if v < 0 else 'E'}"


# =============================================================================
# FIGURE
# =============================================================================
def make_figure(cfg):
    fs = cfg.FONT_SIZE
    plt.rcParams.update({"font.size": fs})
    pc = ccrs.PlateCarree()
    lon2d, lat2d, F, incl = igrf_grid(cfg)

    fig = plt.figure(figsize=(cfg.FIG_W, cfg.FIG_H), layout="constrained")
    ax = fig.add_subplot(projection=pc)
    ax.set_extent(cfg.EXTENT, crs=pc)

    # ---- field intensity ----------------------------------------------------
    # filled levels cover every value inside the map, so the colorbar needs no arrows
    lo0, lo1, la0, la1 = cfg.EXTENT
    vis = (lon2d >= lo0) & (lon2d <= lo1) & (lat2d >= la0) & (lat2d <= la1)
    step = cfg.B_STEP
    levels = np.arange(np.floor(F[vis].min() / step) * step,
                       np.ceil(F[vis].max() / step) * step + 1e-6, step)
    cs = ax.contourf(lon2d, lat2d, F, levels=levels, cmap=cfg.CMAP,
                     extend="neither", transform=pc, zorder=1)
    cl = ax.contour(lon2d, lat2d, F, levels=[v for v in cfg.B_LINES if levels[0] < v < levels[-1]], colors="white",
                    linewidths=0.6, alpha=0.7, transform=pc, zorder=2)
    ax.clabel(cl, fmt=lambda v: f"{v / 1000:.0f}k", fontsize=0.75 * fs, inline=True)

    # ---- geography ----------------------------------------------------------
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="k", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="k", zorder=4)
    states = cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines",
                                          "50m", facecolor="none")
    ax.add_feature(states, linewidth=0.3, edgecolor="0.25", zorder=4)

    # ---- magnetic (dip) equator: I = 0 -------------------------------------
    ax.contour(lon2d, lat2d, incl, levels=[0], colors="red", linewidths=2.2,
               linestyles="--", transform=pc, zorder=5)
    # label it near the western edge of the map
    j = np.argmin(np.abs(lon2d[0] - (lo0 + 6)))
    i = np.nanargmin(np.abs(incl[:, j]))
    ax.text(lon2d[0, j], lat2d[i, 0] + 1.2, "Magnetic equator", color="red",
            fontsize=0.85 * fs, fontweight="bold", ha="left", va="bottom", transform=pc,
            zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axhline(0, color="k", lw=0.8, ls=":", zorder=3)        # geographic equator

    # ---- SAA minimum --------------------------------------------------------
    if cfg.MARK_SAA_MIN:
        k = np.nanargmin(np.where(vis, F, np.nan))
        mlon, mlat, mF = lon2d.flat[k], lat2d.flat[k], F.flat[k]
        ax.plot(mlon, mlat, marker="x", color="white", ms=12, mew=3, transform=pc, zorder=6)
        ax.annotate(f"SAA minimum\n{mF:,.0f} nT".replace(",", " "), xy=(mlon, mlat),
                    xycoords=pc._as_mpl_transform(ax), xytext=(0, 14),
                    textcoords="offset points", ha="center", va="bottom",
                    color="white", fontsize=0.8 * fs, fontweight="bold", zorder=6)

    # ---- Cachoeira Paulista -------------------------------------------------
    import ppigrf
    sBe, sBn, sBu = (float(np.asarray(c).squeeze()) for c in
                     ppigrf.igrf(cfg.SITE_LON, cfg.SITE_LAT, cfg.MAP_ALT_KM, cfg.DATE))
    sF = np.sqrt(sBe ** 2 + sBn ** 2 + sBu ** 2)
    sI = np.degrees(np.arctan2(-sBu, np.hypot(sBe, sBn)))
    ax.plot(cfg.SITE_LON, cfg.SITE_LAT, marker="*", color="gold", mec="k", mew=1.2,
            ms=22, transform=pc, zorder=7)
    ax.annotate(f"{cfg.SITE_NAME}\n{fmt_lat(cfg.SITE_LAT)}, {fmt_lon(cfg.SITE_LON)}\n"
                f"F = {sF:,.0f} nT, I = {sI:.1f}°".replace(",", " "),
                xy=(cfg.SITE_LON, cfg.SITE_LAT), xycoords=pc._as_mpl_transform(ax),
                xytext=(0.97, 0.04), textcoords="axes fraction", ha="right", va="bottom", multialignment="left",
                fontsize=1.0 * fs, zorder=7,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="k", lw=0.8, alpha=0.92),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3,
                                shrinkA=0, shrinkB=8))

    # ---- lat / lon grid -----------------------------------------------------
    st = cfg.TICK_STEP_DEG
    xt = np.arange(np.ceil(lo0 / st) * st, lo1 + 1e-6, st)
    yt = np.arange(np.ceil(la0 / st) * st, la1 + 1e-6, st)
    ax.set_xticks(xt, crs=pc)
    ax.set_yticks(yt, crs=pc)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.gridlines(xlocs=xt, ylocs=yt, linewidth=0.4, color="0.3", alpha=0.6, linestyle=":")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    cb = fig.colorbar(cs, ax=ax, orientation="vertical", shrink=0.85, pad=0.02)
    cb.set_label(f"Total field intensity F (nT), IGRF {cfg.DATE:%Y-%m-%d}")
    return fig


# =============================================================================
# MAIN
# =============================================================================
def main():
    cfg = Config()
    p = argparse.ArgumentParser(description="Geomagnetic field intensity over Brazil")
    p.add_argument("--date", help="IGRF date, YYYY-MM-DD")
    p.add_argument("--output")
    p.add_argument("--no-show", action="store_true")
    a, _ = p.parse_known_args()
    if a.date:
        cfg = replace(cfg, DATE=datetime.fromisoformat(a.date))
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.no_show:
        cfg = replace(cfg, SHOW=False)

    fig = make_figure(cfg)
    out = Path(cfg.OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (cfg.OUTPUT or f"brazil_field_map_{cfg.DATE:%Y%m%d}.png")
    fig.savefig(path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved: {path.resolve()}")
    if cfg.SHOW:
        plt.show()


if __name__ == "__main__":
    main()

# %%
