#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vap_proba_Lshell.py   (v5)
==========================
L-time spectrograms of electron flux from PROBA-V/EPT and the Van Allen Probes
(RBSP-A and RBSP-B), plus the SYM-H index, in ONE figure with a shared time axis:

    SYM-H                      (OMNI HRO 1 min, CDAWeb)
    HOPE    10 keV             (RBSP-ECT L3 pitch-angle, electrons)
    MagEIS  50, 100, 300, 500, 700 keV   (RBSP-ECT L3 sectors, electrons)
    PROBA-V 500-600 keV, 600-700 keV     (EPT L1d, local files)

    x = time (UTC)   y = L (McIlwain)   color = differential electron flux
                                                [1/(s cm2 sr MeV)]

v6: only RBSP-B (Config.RBSP_PROBES), panels SYM-H, HOPE 10 keV, MagEIS 100/300/500
keV and PROBA-V 500-700 keV (500-600 + 600-700 keV combined); y-axis and color
limits of every panel in PANEL_LIMITS at the top of the file.

What changed with respect to v4 (vap_proba_Lstar.py)
----------------------------------------------------
    * y axis = McIlwain L instead of Roederer L*.
        - Van Allen Probes: the L stored in the ECT L3 files
          (MagEIS: 'L'; HOPE: 'L_Ele'), 90 deg particles, IGRF + OP77Q.
        - PROBA-V: Lm from IRBEM (Config.L_AXIS = "LM", default), computed in the
          same call as v4 (same disk cache: nothing is recomputed if v4 already
          ran for the period).  "LI" uses the L column of the EPT file instead.
    * Van Allen panels: RBSP-A and RBSP-B are drawn in the SAME panel but as two
      SEPARATE series (different marker per probe, legend).  The samples of one
      probe are never interpolated, averaged or binned together with the other.
      By default the samples are plotted at their NATIVE time resolution
      (RBSP_BIN_S = 0: no time binning at all).  If RBSP_BIN_S > 0 the binning is
      done per probe and per file, so the probes are still never mixed.
    * In PLOT_MODE = "GRID" only the PROBA-V panels are gridded; the Van Allen
      panels are always scatter (a grid would merge the two probes in a cell).

Van Allen Probes data: what is plotted
--------------------------------------
    * Flux: unidirectional differential flux FEDU, converted from 1/(cm2 s sr keV)
      to 1/(cm2 s sr MeV) (x 1000) so that all panels share the PROBA-V unit.
      MagEIS uses 'FEDU_CORR' (background-corrected) when it exists, otherwise
      'FEDU' (Config.MAGEIS_FLUX_VARS).
    * Energy: the channel whose centroid is nearest to the requested value
      (Config.RBSP_CHANNELS).  The centroid actually used is printed and written in
      the panel title.
    * Pitch angle: bins within RBSP_PA_CENTER +/- RBSP_PA_HALF (default 90 +/- 20
      deg) are averaged (this is an average over pitch-angle bins of ONE sample of
      ONE probe, not across probes or times).

Caveats (physics)
-----------------
    * L of the Van Allen files: IGRF + OP77Q (quiet).  Lm of PROBA-V: IGRF + T05
      (Qin-Denton drivers) by default.  During a storm the two models differ, so a
      given field line can appear at a different L in each mission.  Use
      --lstar-field IGRF to put PROBA-V on IGRF only, or --l-axis LI for the L of
      the EPT file.
    * McIlwain L is not an adiabatic invariant: during storms part of the L
      changes are field changes (Dst effect), not particle transport.
    * PROBA-V flux is for the local pitch angle of the EPT look direction and
      depends on longitude (SAA) and hemisphere even at fixed L.
    * EPT electron channels below L ~ 2 (SAA, inner belt) are likely contaminated
      by energetic protons; a dashed line marks L_CONTAM_LINE on the PROBA-V panels.

This file IMPORTS global_field_map.py (put both in the same folder): the drivers
(Qin-Denton / OMNI2), the IRBEM import and the disk cache are reused from there.

PROBA-V data: download the EPT L1d files by hand from the ESA SWE portal and save
them as <PROBAV_DIR>/YYYYMM/PROBAV_EPT_YYYYMMDD_L1d.dat[.gz].
Van Allen Probes (SPDF) and OMNI (CDAWeb) files are downloaded automatically the
first time and kept in RBSP_DIR / OMNI_DIR.

Usage
-----
    python vap_proba_Lshell.py
    python vap_proba_Lshell.py --start 2015-06-22 --end 2015-06-24
    python vap_proba_Lshell.py --l-axis LI                  # PROBA-V: L of the EPT file
    python vap_proba_Lshell.py --lstar-field IGRF           # PROBA-V Lm with IGRF only
    python vap_proba_Lshell.py --rbsp-bin-s 60              # bin RBSP in 60 s (per probe)
    python vap_proba_Lshell.py --no-rbsp --no-symh --no-download
    python vap_proba_Lshell.py --plot-mode GRID --chi2-max 5

Required packages: numpy, pandas, matplotlib, cdflib, spacepy (with IRBEM), and
everything global_field_map.py imports at module level (cartopy).

All times are UTC.  Distances in Earth radii (Re = 6371.2 km, as in IRBEM).
"""

#%%
# =============================================================================
# SECTION 0 - IMPORTS
# =============================================================================
import argparse
import gzip
import hashlib
import io
import re
import time
import urllib.request
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

import spacepy, spacepy.time   # garante o spacepy.rc completo antes de qualquer worker

# Reused from the map script (same folder).
from probav_download import get_file
from global_field_map import (Config as MapConfig, get_omnivals, _irbem, disk_cache,
                              lstar_ext_model, lstar_field_label, RE_KM)


#%%
# =============================================================================
# PANEL LIMITS  (edit here: y axis and color scale of every panel)
# =============================================================================
# Per panel:
#   "L"    = (L min, L max) of the y axis
#   "flux" = (vmin, vmax) of the color scale [1/(cm2 s sr MeV)]; None = automatic
#            (percentiles FLUX_AUTO_PCT of the panel).  The limits used, the data
#            range and the fraction of points above vmax (= saturated) are printed
#            on every run, so you can copy good values here.
# The keys must match the panel names: "HOPE 10 keV", "MagEIS 100 keV", ...,
# "PROBA-V 500-700 keV".  A panel not listed uses DEFAULT_L and automatic flux.
SYMH_LIMITS = (None, None)                  # nT, (min, max); None = automatic

# Vertical dashed lines across ALL panels, explained at the top of the figure.
# (tag, description, time): time = datetime (UTC), or "SYMH_MIN" = time of the
# minimum of SYM-H in the plotted period (found automatically).  () = no lines.
EVENT_LINES = (
    ("(i)", "arrival of the structure (SYM-H sudden impulse)", datetime(2015, 6, 21, 16, 45)),
    ("(ii)", "Dst minimum (SYM-H minimum)", "SYMH_MIN"),
)
EVENT_LINE_STYLE = dict(color="k", ls="--", lw=3.0)

# Color = log10 of the flux [1/(cm2 s sr MeV)]: all color limits are in log10
# units (e.g. 6.0 = 1e6).
# COMMON_FLUX_LOG: one scale shared by every panel whose "flux" below is None
#                  (easier to compare them).  None inside = automatic from the
#                  data of those panels together.
# "flux" of a panel: its own scale (overrides COMMON_FLUX_LOG).
COMMON_FLUX_LOG = (3.0, 9.0)                # MagEIS 100 / 300 / 500 keV
PANEL_LIMITS = {
    # own scales: MagEIS 32 keV is much higher and PROBA-V much lower than the rest
    "MagEIS 32 keV":       dict(L=(1.0, 6.5), flux=(6.0, 9.5)),
    "MagEIS 100 keV":      dict(L=(1.0, 6.5), flux=None),
    "MagEIS 300 keV":      dict(L=(1.0, 6.5), flux=None),
    "MagEIS 500 keV":      dict(L=(1.0, 6.5), flux=None),
    "PROBA-V 500-700 keV": dict(L=(1.0, 6.5), flux=(2.0, 6.5)),
}
DEFAULT_L = (1.0, 6.5)
FLUX_AUTO_PCT = (1.0, 99.9)                 # automatic color limits: (low, high) percentiles


def panel_limits(key):
    """(L min, L max, own log10 flux limits or None) of the panel `key`."""
    lim = PANEL_LIMITS.get(key, {})
    lmin, lmax = lim.get("L", DEFAULT_L)
    return float(lmin), float(lmax), lim.get("flux")


#%%
# =============================================================================
# SECTION 1 - CONFIGURATION
# =============================================================================
@dataclass
class Config:
    # ---- period (END is exclusive) ------------------------------------------
    START: datetime = datetime(2015, 6, 21)
    END: datetime = datetime(2015, 6, 30)

    # ---- PROBA-V energy channels: (panel label, column(s) of the L1d file) --
    # electron limits 0.5 0.6 0.7 0.8 1.0 2.4 8.0 MeV, so
    # e-fl-00 = 500-600 keV and e-fl-01 = 600-700 keV.
    # A tuple of columns = one wider channel: the differential flux of the
    # sub-channels averaged with their energy widths as weights (here 0.1 MeV
    # each), i.e. the mean differential flux over 500-700 keV.  A sample is
    # used only if ALL sub-channels are valid in it.
    # Two separate panels instead:  (("500-600 keV", "e-fl-00"), ("600-700 keV", "e-fl-01"))
    CHANNELS: tuple = (("500-700 keV", ("e-fl-00", "e-fl-01")),)
    CH_WIDTH_MEV: tuple = (("e-fl-00", 0.1), ("e-fl-01", 0.1))

    # ---- PROBA-V local data -------------------------------------------------
    PROBAV_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/PROBAV_EPT"
    PRINT_HEADER: bool = True               # print the header of the first file read

    # ---- Van Allen Probes (RBSP-ECT L3, downloaded from SPDF) ---------------
    RBSP_ON: bool = True
    RBSP_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/RBSP_ECT"
    RBSP_PROBES: tuple = ("b",)             # ("a", "b") for both probes
    # (instrument, nominal energy in keV); one panel each, in this order.
    # MagEIS lowest channel = 32 keV (centroids 32, 54, 75, 102, 132, 168, ... keV)
    RBSP_CHANNELS: tuple = (("MAGEIS", 32.0),
                            ("MAGEIS", 100.0), ("MAGEIS", 300.0), ("MAGEIS", 500.0))
    RBSP_PA_CENTER: float = 90.0            # local pitch angle (deg) ...
    RBSP_PA_HALF: float = 20.0              # ... +/- this half-width is averaged
    RBSP_E_TOL: float = 0.35                # max |E_channel - E_requested| / E_requested
    MAGEIS_FLUX_VARS: tuple = ("FEDU_CORR", "FEDU")   # first one present is used
    # 0 = no time binning: every sample of each probe at its native cadence
    # (MagEIS ~11 s, HOPE ~22 s).  > 0 = median in bins of this many seconds,
    # done separately for each probe (the probes are never mixed).
    RBSP_BIN_S: int = 0
    # one marker per probe (same panel, separate series)
    RBSP_MARKERS: tuple = (("A", "^"), ("B", "o"))
    DOWNLOAD: bool = True                   # download missing RBSP / OMNI files

    # ---- SYM-H (OMNI HRO 1 min, CDAWeb) -------------------------------------
    SYMH_ON: bool = True
    OMNI_DIR: str = "/Users/karen/Projects/particle_precipitation/scripts/OMNI"

    # ---- quality control (PROBA-V) ------------------------------------------
    CHI2_MAX: Optional[float] = 10.0        # e-Chi2 >= this -> discarded (None = no cut)
    FLAG_OK: Optional[tuple] = None         # keep only these FLAG values (None = all)
    MASK_FLOOR: bool = True                 # mask the quantized floor flux
    FLOOR_FRAC: float = 0.01
    PA_RANGE: Optional[tuple] = None        # local pitch-angle cut (0-90 deg), None = all

    # ---- time binning / DataFrame (PROBA-V) ---------------------------------
    BIN_S: int = 60                         # seconds; flux = median, position = mean

    # ---- L (PROBA-V) --------------------------------------------------------
    # Which L goes on the y axis of the PROBA-V panels:
    #   "LM"    McIlwain L from IRBEM (default)
    #   "LI"    L-shell column 'LI' of the EPT file itself
    #   "LSTAR" Roederer L* (as in v4; the Van Allen panels stay in L)
    # The Van Allen panels always use the McIlwain L stored in their files.
    L_AXIS: str = "LM"
    LSTAR_FIELD: str = "EXTERNAL"           # "IGRF" or "EXTERNAL" (as in global_field_map)
    EXTERNAL_MODEL: str = "T05"
    # Reference point of the IRBEM call (same as v4, so the v4 cache is reused):
    #   "EQUATORIAL" field line traced to the magnetic equator, Lm/L* computed
    #                there for alpha_eq = LSTAR_ALPHA_DEG (90 deg, as the files of
    #                the Van Allen Probes)
    #   "LOCAL"      at the spacecraft, local pitch angle LSTAR_ALPHA_DEG
    LSTAR_METHOD: str = "EQUATORIAL"
    LSTAR_ALPHA_DEG: float = 90.0
    CHUNK: int = 240                        # points per IRBEM call (= cache unit)
    QD_DIR: str = "QinDenton"
    CACHE_DIR: str = ".map_cache"

    # ---- plot ---------------------------------------------------------------
    PLOT_MODE: str = "SCATTER"              # PROBA-V panels: "SCATTER" or "GRID"
    SCATTER_S: float = 50.0                 # marker size (area, pt^2), PROBA-V panels
    SCATTER_S_RBSP: float = 30.0            # marker size (area, pt^2), Van Allen orbits
    SIDE_LABEL_PAD: float = 62.0            # distance (points) of the panel name from the y axis
    TIME_BIN_H: float = 0.5                 # GRID: hours per column
    L_BIN: float = 0.1                      # GRID: L bin
    # (y-axis and color limits: PANEL_LIMITS at the top of the file)
    L_CONTAM_LINE: Optional[float] = None   # e.g. 2.0: dashed line: proton contamination below (None = off)
    CMAP: str = "jet"
    PANEL_H: float = 4.0                    # height (inches) of each flux panel
    SYMH_H: float = 2.8                     # height (inches) of the SYM-H panel
    FIG_W: float = 17.0                     # figure width (inches)
    FONT_SIZE: float = 20.0                 # every text of the main figure ...
    YLABEL_SIZE: float = 26.0               # ... except the y-axis labels (L, panel names, SYM-H)
    OUTPUT_DIR: str = "figures"
    OUTPUT: str = ""                        # empty = automatic name
    SAVE_CSV: bool = True
    DIAG: bool = True                       # also save the validity map (lon x lat)
    DPI: int = 200
    SHOW: bool = True


def ch_name(label):
    """'500-600 keV' -> 'flux_500_600keV' (DataFrame column name)."""
    return "flux_" + label.replace(" ", "").replace("-", "_")


def ch_cols(col):
    """'e-fl-00' -> ('e-fl-00',);  ('e-fl-00', 'e-fl-01') -> the same tuple."""
    return (col,) if isinstance(col, str) else tuple(col)


def raw_cols(cfg):
    """All L1d flux columns needed by cfg.CHANNELS (no repetition, in order)."""
    out = []
    for _, col in cfg.CHANNELS:
        for c in ch_cols(col):
            if c not in out:
                out.append(c)
    return out


def method_key(cfg):
    """Validated, upper-case LSTAR_METHOD."""
    key = str(cfg.LSTAR_METHOD).strip().upper()
    if key not in ("EQUATORIAL", "LOCAL"):
        raise ValueError(f"LSTAR_METHOD must be 'EQUATORIAL' or 'LOCAL' (got {cfg.LSTAR_METHOD!r}).")
    return key


def axis_info(cfg, field_label):
    """(DataFrame column, y-axis label, tag for the title) of cfg.L_AXIS (PROBA-V)."""
    key = str(cfg.L_AXIS).strip().upper()
    alpha_txt = (f"alpha_eq={cfg.LSTAR_ALPHA_DEG:g} deg" if method_key(cfg) == "EQUATORIAL"
                 else f"alpha_local={cfg.LSTAR_ALPHA_DEG:g} deg")
    if key == "LM":
        return "L_m", "L", f"L: McIlwain, {field_label}, {alpha_txt}"
    if key == "LI":
        return "L_file", "L (EPT file)", "L: column LI of the EPT file"
    if key == "LSTAR":
        return "L_star", "L*", f"L*: {field_label}, {alpha_txt}"
    raise ValueError(f"L_AXIS must be 'LM', 'LI' or 'LSTAR' (got {cfg.L_AXIS!r}).")


def rbsp_label(inst, energy_kev):
    """('MAGEIS', 500.0) -> 'MagEIS 500 keV' (panel label and dict key)."""
    name = "HOPE" if str(inst).upper() == "HOPE" else "MagEIS"
    return f"{name} {energy_kev:g} keV"


#%%
# =============================================================================
# SECTION 2 - FIND AND READ PROBA-V/EPT L1d FILES (local)
# =============================================================================
def get_day_file(cfg, day):
    """
    Path of the L1d file of `day` (gz or plain text), or None (day skipped).
    Looks in PROBAV_DIR, then in the Google Drive folder; if it is in neither, it
    is downloaded from the ESA portal (see probav_download.py).
    """
    base = Path(cfg.PROBAV_DIR).expanduser()
    name = f"PROBAV_EPT_{day:%Y%m%d}_L1d.dat"
    for folder in (base / f"{day:%Y%m}", base):
        for cand in (folder / (name + ".gz"), folder / name):
            if cand.exists() and cand.stat().st_size > 0:
                return cand
    return get_file(day)


_HEADER_PRINTED = False


def read_ept_file(path, cfg):
    """
    Read one EPT L1d file.  The header line (column names) is found by looking
    for 'e-fl-00'.  Returns a DataFrame with: time, flag, chi2, flux columns of
    cfg.CHANNELS, pitch, rad_km, lon, lat, LI (NaN where 0 = not computed).
    """
    global _HEADER_PRINTED
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    names = None
    hdr = None
    for i, ln in enumerate(lines[:200]):
        toks = ln.replace("#", " ").split()
        if "e-fl-00" in toks:
            names, hdr = toks, i
            break
    if names is None:
        raise ValueError(f"'{path}': no header line with 'e-fl-00' in the first 200 lines. "
                         "First lines:\n" + "\n".join(lines[:30]))
    if cfg.PRINT_HEADER and not _HEADER_PRINTED:
        print(f"--- header of {Path(path).name} (lines before the column names) ---")
        print("\n".join(lines[:hdr + 1]))
        print("--- end of header ---")
        _HEADER_PRINTED = True

    rows = [ln for ln in lines[hdr + 1:] if ln.strip() and not ln.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"'{path}' has no data rows.")
    if len(rows[0].split()) != len(names):
        raise ValueError(f"'{path}': {len(names)} column names but {len(rows[0].split())} "
                         "values in the first data row.")
    d = pd.read_csv(io.StringIO("\n".join(rows)), sep=r"\s+", header=None, names=names)

    need = ["Y", "M", "D", "H", "MI", "S", "mS", "e-Chi2", "Pitch", "Rad", "Long", "Lat"]
    need += raw_cols(cfg)
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise KeyError(f"'{path}' lacks the columns {missing}.  Available: {list(d.columns)}")

    t = pd.to_datetime(pd.DataFrame({"year": d["Y"], "month": d["M"], "day": d["D"],
                                     "hour": d["H"], "minute": d["MI"], "second": d["S"]}))
    t = t + pd.to_timedelta(d["mS"], unit="ms")
    out = pd.DataFrame({"time": t, "chi2": d["e-Chi2"], "pitch": d["Pitch"],
                        "rad_km": d["Rad"], "lon": d["Long"], "lat": d["Lat"]})
    out["flag"] = d["FLAG"] if "FLAG" in d.columns else 0
    if "LI" in d.columns:                                   # 0 = not calculated
        out["LI"] = d["LI"].astype(float).where(d["LI"] > 0)
    else:
        out["LI"] = np.nan
    for col in raw_cols(cfg):
        out[col] = d[col].astype(float)
    return out


def load_proba_v(cfg):
    """Read all days of [START, END) from the local folder."""
    first = datetime(cfg.START.year, cfg.START.month, cfg.START.day)
    last = cfg.END - timedelta(seconds=1)
    last = datetime(last.year, last.month, last.day)
    frames = []
    day = first
    while day <= last:
        path = get_day_file(cfg, day)
        if path is not None:
            try:
                frames.append(read_ept_file(path, cfg))
                print(f"  {day:%Y-%m-%d}: {len(frames[-1])} samples read  ({path.name})")
            except Exception as err:
                warnings.warn(f"{day:%Y-%m-%d}: could not read '{path}' ({type(err).__name__}: {err})")
        day += timedelta(days=1)
    if not frames:
        raise RuntimeError(f"No PROBA-V/EPT data could be read from '{cfg.PROBAV_DIR}' "
                           "(see the warnings above).")
    return pd.concat(frames, ignore_index=True)


#%%
# =============================================================================
# SECTION 3 - CLEAN AND BIN  ->  DataFrame  (PROBA-V)
# =============================================================================
def mask_quantized_floor(df, cfg):
    """Mask the quantized floor of each channel (most frequent value, <= median)."""
    for c in raw_cols(cfg):
        lab = c
        v = df[c].dropna()
        if v.empty:
            continue
        vc = v.round(3).value_counts()
        top, frac = float(vc.index[0]), float(vc.iloc[0]) / len(v)
        med = float(v.median())
        common = {float(k): int(n) for k, n in vc.head(3).items()}
        print(f"  {lab}: most frequent fluxes {common}  (top = {100 * frac:.1f}% of "
              f"{len(v)} valid samples, median = {med:.4g})")
        if cfg.MASK_FLOOR and frac > cfg.FLOOR_FRAC and top <= med:
            sel = df[c] <= top * (1.0 + 1e-6)
            print(f"    -> floor {top:g} detected: {int(sel.sum())} samples <= floor masked")
            df.loc[sel, c] = np.nan
    return df


def bin_proba_v(raw, cfg):
    """
    Quality mask + time binning.  Returns a DataFrame indexed by the CENTER of
    each time bin with columns: one flux column per channel (median of the bin),
    pitch_deg, lat, lon, rad_Re, L_file, n_samples.
    """
    df = raw[(raw["time"] >= cfg.START) & (raw["time"] < cfg.END)].copy()
    if df.empty:
        raise RuntimeError("No samples inside [START, END).")
    flux_cols = raw_cols(cfg)

    if np.nanmedian(df["rad_km"]) < 3000.0:
        warnings.warn("'Rad' looks like an altitude (< 3000 km): adding the Earth radius.")
        df["rad_km"] = df["rad_km"] + RE_KM
    print(f"  median geocentric radius = {np.nanmedian(df['rad_km']):.0f} km")

    fl = df["flag"].value_counts().head(8).to_dict()
    print(f"  FLAG values (value: count) = {fl}")
    if cfg.FLAG_OK is not None:
        bad = ~df["flag"].isin(cfg.FLAG_OK)
        df.loc[bad, flux_cols] = np.nan
        print(f"  FLAG not in {tuple(cfg.FLAG_OK)}: {int(bad.sum())} samples masked")

    q = np.nanpercentile(df["chi2"], [50, 90, 99])
    print(f"  e-Chi2 percentiles 50/90/99 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}")
    if cfg.CHI2_MAX is not None:
        bad = ~(df["chi2"] < cfg.CHI2_MAX)
        df.loc[bad, flux_cols] = np.nan
        print(f"  chi2 >= {cfg.CHI2_MAX}: {int(bad.sum())} samples masked")

    for c in flux_cols:
        df.loc[~(df[c] > 0), c] = np.nan
    df = mask_quantized_floor(df, cfg)

    p = df["pitch"].to_numpy(float)
    p = np.where((p >= 0) & (p <= 180), p, np.nan)
    df["pa"] = np.where(p > 90, 180 - p, p)         # fold to 0-90 deg
    if cfg.PA_RANGE is not None:
        lo, hi = cfg.PA_RANGE
        df = df[(df["pa"] >= lo) & (df["pa"] <= hi)]
        print(f"  pitch-angle cut {lo}-{hi} deg: {len(df)} samples kept")

    # channel flux per sample: one column, or the width-weighted mean of the
    # sub-channels (NaN unless all of them are valid in that sample)
    widths = dict(cfg.CH_WIDTH_MEV)
    for lab, col in cfg.CHANNELS:
        cols = ch_cols(col)
        if len(cols) == 1:
            df[ch_name(lab)] = df[cols[0]]
            continue
        w = np.array([float(widths.get(c, 1.0)) for c in cols])
        F = df[list(cols)].to_numpy(float)
        df[ch_name(lab)] = (F @ w) / w.sum()            # NaN in any sub-channel -> NaN
        n_ok = int(np.isfinite(df[ch_name(lab)]).sum())
        print(f"  {lab}: combined from {list(cols)} (widths {w.tolist()} MeV): "
              f"{n_ok} samples with all sub-channels valid")

    df["tbin"] = df["time"].dt.floor(f"{int(cfg.BIN_S)}s")
    lonr = np.deg2rad(df["lon"])
    df["lx"], df["ly"] = np.cos(lonr), np.sin(lonr)  # circular mean of longitude
    g = df.groupby("tbin")
    out = pd.DataFrame({ch_name(lab): g[ch_name(lab)].median() for lab, _ in cfg.CHANNELS})
    out["pitch_deg"] = g["pa"].mean()
    out["lat"] = g["lat"].mean()
    out["lon"] = np.rad2deg(np.arctan2(g["ly"].mean(), g["lx"].mean()))
    out["rad_Re"] = g["rad_km"].mean() / RE_KM
    out["L_file"] = g["LI"].median()
    out["n_samples"] = g.size()
    out.index = out.index + pd.Timedelta(seconds=cfg.BIN_S / 2.0)
    out.index.name = "time"
    fcols = [ch_name(lab) for lab, _ in cfg.CHANNELS]
    out = out.dropna(subset=fcols, how="all")
    out = out.dropna(subset=["lat", "lon", "rad_Re"])
    print(f"  DataFrame: {len(out)} time bins of {cfg.BIN_S} s")
    return out


#%%
# =============================================================================
# SECTION 4 - Lm (AND L*) ALONG THE PROBA-V ORBIT
# =============================================================================
def magnetic_equator_coords(irb, spc, ticks, loci, ext, omnivals, n):
    """
    Trace the field line through each spacecraft position to the magnetic
    equator (IRBEM find_magequator).  Returns (Coords GEO car Re, bad[n]).
    `bad` rows hold a dummy position; the caller sets their results to NaN.
    """
    eq = irb.find_magequator(ticks, loci, extMag=ext, omnivals=omnivals)
    key = next((k for k in ("loci", "XGEO", "xGEO", "GEO") if k in eq), None)
    if key is None:
        raise KeyError(f"find_magequator: no equator-position key in output; keys = {list(eq.keys())}")
    pos = eq[key]
    x = np.asarray(getattr(pos, "data", pos), dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 3)
    if x.shape != (n, 3) and x.shape == (3, n):
        x = x.T
    if x.shape != (n, 3):
        raise ValueError(f"find_magequator['{key}'] has shape {x.shape}, expected ({n}, 3).")
    bad = (~np.isfinite(x).all(axis=1)
           | (np.abs(x) > 1e10).any(axis=1)             # IRBEM fill = -1e31
           | (np.linalg.norm(np.nan_to_num(x), axis=1) < 1.0))
    x = np.where(bad[:, None], np.array([[4.0, 0.0, 0.0]]), x)
    coords = spc.Coords(x, "GEO", "car", units=["Re", "Re", "Re"], ticks=ticks)
    return coords, bad


def add_lstar(df, cfg, mcfg):
    """
    Add the columns 'L_m' (McIlwain L) and 'L_star' to `df` with IRBEM get_Lstar,
    in chunks of cfg.CHUNK points, each chunk cached on disk.  The cache key is
    the same as in v4, so a period already computed there is read from disk.
    """
    method = method_key(cfg)
    alpha = float(cfg.LSTAR_ALPHA_DEG)
    ext = lstar_ext_model(mcfg)
    irb, spc, spt = _irbem()
    n = len(df)
    t = df.index.to_pydatetime()
    xyz = np.column_stack([df["rad_Re"].to_numpy(float),
                           df["lat"].to_numpy(float),
                           df["lon"].to_numpy(float)])          # GEO spherical: r, lat, lon
    L = np.full((n, 2), np.nan)                                 # columns: L*, Lm
    n_chunks = int(np.ceil(n / cfg.CHUNK))
    t_start = time.time()
    print(f"Computing Lm/L* ({lstar_field_label(mcfg)}, method = {method}, "
          f"alpha = {alpha:g} deg) for {n} points in {n_chunks} chunks of {cfg.CHUNK}...")

    for k, i0 in enumerate(range(0, n, cfg.CHUNK)):
        sl = slice(i0, min(n, i0 + cfg.CHUNK))
        m = sl.stop - sl.start
        key = dict(kind="probav_lstar_v3", method=method, t0=t[sl][0].isoformat(), n=int(m),
                   ext=str(ext), alpha=alpha,
                   h=hashlib.sha1(np.round(xyz[sl], 4).tobytes()).hexdigest())

        def _calc(sl=sl, m=m):
            ticks = spt.Ticktock(list(t[sl]), "UTC")
            loci = spc.Coords(xyz[sl], "GEO", "sph", units=["Re", "deg", "deg"], ticks=ticks)
            omnivals = get_omnivals(mcfg, ticks, ext)
            bad = np.zeros(m, dtype=bool)
            if method == "EQUATORIAL":
                loci_use, bad = magnetic_equator_coords(irb, spc, ticks, loci, ext, omnivals, m)
            else:
                loci_use = loci
            out = irb.get_Lstar(ticks, loci_use, alpha=[alpha],
                                extMag=ext, omnivals=omnivals)
            cols = []
            for name in ("Lstar", "Lm"):
                if name in out:
                    v = np.asarray(out[name], dtype=float)
                    if v.ndim > 1:
                        v = v[:, 0]
                else:
                    warnings.warn(f"IRBEM output has no '{name}' key; keys = {list(out.keys())}")
                    v = np.full(m, np.nan)
                v = v.copy()
                v[(v <= 0) | (v > 50) | ~np.isfinite(v)] = np.nan   # IRBEM fill = -1e31
                v[bad] = np.nan
                cols.append(v)
            return np.column_stack(cols)

        try:
            L[sl] = disk_cache(mcfg, key, _calc)
        except Exception as err:
            warnings.warn(f"L chunk {k + 1}/{n_chunks} failed ({type(err).__name__}: {err}); "
                          "NaN for these points.")
        el = time.time() - t_start
        print(f"  chunk {k + 1}/{n_chunks} done, {el:.0f} s elapsed", flush=True)

    out = df.copy()
    out["L_star"] = L[:, 0]
    out["L_m"] = L[:, 1]
    n_s, n_m = int(np.isfinite(L[:, 0]).sum()), int(np.isfinite(L[:, 1]).sum())
    print(f"  Lm valid for {n_m} of {n} points ({100 * n_m / max(n, 1):.0f}%)")
    print(f"  L* valid for {n_s} of {n} points ({100 * n_s / max(n, 1):.0f}%)")
    print(f"  L (EPT file) valid for {int(out['L_file'].notna().sum())} of {n} points")
    if n_m == 0 and str(cfg.L_AXIS).upper() == "LM":
        warnings.warn("Lm is NaN everywhere (see the warnings above for the IRBEM error): "
                      "try --lstar-field IGRF, or --l-axis LI (L from the EPT file).")
    return out


#%%
# =============================================================================
# SECTION 5 - DOWNLOAD HELPERS AND CDF READER (Van Allen Probes, OMNI)
# =============================================================================
_UA = {"User-Agent": "Mozilla/5.0 (vap_proba_Lshell.py)"}
_LISTING_CACHE = {}


def http_get_text(url, timeout=60):
    """Text of an HTTP(S) page (directory listing)."""
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_download(url, dest, timeout=120, tries=4):
    """Download `url` into `dest`, retrying (network hiccups) before giving up."""
    for k in range(1, tries + 1):
        try:
            return _http_download_once(url, dest, timeout)
        except Exception as err:
            if k == tries:
                raise
            wait = 5 * k
            print(f"    download of {Path(dest).name} failed ({type(err).__name__}: {err}); "
                  f"retry {k}/{tries - 1} in {wait} s")
            time.sleep(wait)


def _http_download_once(url, dest, timeout):
    """Stream `url` into `dest` (via a .part file, renamed when complete)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers=_UA)
    t0 = time.time()
    done = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while True:
            blk = resp.read(1 << 20)
            if not blk:
                break
            fh.write(blk)
            done += len(blk)
    tmp.replace(dest)
    print(f"    downloaded {dest.name}  ({done / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    return dest


def remote_listing(dir_url):
    """Names of the .cdf links in an Apache-style directory listing (cached)."""
    if dir_url not in _LISTING_CACHE:
        html = http_get_text(dir_url)
        _LISTING_CACHE[dir_url] = re.findall(r'href="([^"?#]*\.cdf)"', html)
    return _LISTING_CACHE[dir_url]


def version_key(name):
    """'..._v7.1.0.cdf' -> (7, 1, 0), so that the highest version sorts last."""
    m = re.search(r"_v(\d+(?:\.\d+)*)\.cdf$", str(name))
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)


def pick_remote(dir_url, pattern):
    """Highest-version file name in `dir_url` matching the regex `pattern`, or None."""
    names = [n.split("/")[-1] for n in remote_listing(dir_url) if re.search(pattern, n)]
    return max(names, key=version_key) if names else None


def pick_local(base, glob):
    """Highest-version non-empty file matching `glob` under `base` (recursive), or None."""
    base = Path(base).expanduser()
    if not base.exists():
        return None
    cands = [p for p in base.rglob(glob) if p.is_file() and p.stat().st_size > 0]
    return max(cands, key=lambda p: version_key(p.name)) if cands else None


class CdfFile:
    """
    Minimal CDF reader: cdflib if installed, otherwise spacepy.pycdf.
    Methods: names(), var(name), time(name), catdesc(name).  Context manager.
    """

    def __init__(self, path):
        self.path = str(path)
        self._names = None
        try:
            import cdflib
            self._kind, self._lib = "cdflib", cdflib
            self._cdf = cdflib.CDF(self.path)
        except ImportError:
            try:
                from spacepy import pycdf
                self._kind, self._lib = "pycdf", pycdf
                self._cdf = pycdf.CDF(self.path)
            except Exception as err:
                raise ImportError("Reading CDF files needs cdflib (pip install cdflib) or "
                                  f"spacepy.pycdf with the NASA CDF library ({err}).")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if hasattr(self._cdf, "close"):
                self._cdf.close()
        except Exception:
            pass
        return False

    def names(self):
        if self._names is None:
            if self._kind == "cdflib":
                info = self._cdf.cdf_info()
                get = info.get if isinstance(info, dict) else (lambda k, d=None: getattr(info, k, d))
                self._names = list(get("rVariables") or []) + list(get("zVariables") or [])
            else:
                self._names = list(self._cdf.keys())
        return self._names

    def var(self, name):
        if self._kind == "cdflib":
            return np.asarray(self._cdf.varget(name))
        return np.asarray(self._cdf[name][...])

    def time(self, name):
        if self._kind == "cdflib":
            ep = self._cdf.varget(name)
            return pd.DatetimeIndex(pd.to_datetime(self._lib.cdfepoch.to_datetime(ep)))
        return pd.DatetimeIndex(pd.to_datetime(list(self._cdf[name][...])))

    def catdesc(self, name):
        """CATDESC attribute of a variable ('' if not available)."""
        try:
            if self._kind == "cdflib":
                return str(self._cdf.varattsget(name).get("CATDESC", ""))
            return str(self._cdf[name].attrs.get("CATDESC", ""))
        except Exception:
            return ""


#%%
# =============================================================================
# SECTION 6 - VAN ALLEN PROBES (RBSP-ECT L3: HOPE and MagEIS)
# =============================================================================
# CDF layout:
#   MagEIS L3 sectors : Epoch, FEDU[t, E, alpha] (+ FEDU_CORR), FEDU_Energy [keV],
#                       FEDU_Alpha [deg], L  (McIlwain, 90 deg, IGRF + OP77Q)
#   HOPE   L3 pitch   : Epoch_Ele, FEDU[t, E, alpha], HOPE_ENERGY_Ele [eV],
#                       PITCH_ANGLE [deg], L_Ele (McIlwain, IGRF + OP77Q)
RBSP_INST = {
    "MAGEIS": dict(subdir="mageis/sectors/rel04", epoch="Epoch", flux=None,
                   energy="FEDU_Energy", escale=1.0, alpha="FEDU_Alpha",
                   lvar=("L",)),
    "HOPE": dict(subdir="hope/pitchangle/rel04", epoch="Epoch_Ele", flux=("FEDU",),
                 energy="HOPE_ENERGY_Ele", escale=1.0e-3, alpha="PITCH_ANGLE",
                 lvar=("L_Ele", "L")),
}
RBSP_BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/rbsp"
_RBSP_PRINTED = set()


def get_rbsp_file(cfg, probe, inst, day):
    """Local CDF path of (probe, instrument, day); downloads it when missing."""
    spec = RBSP_INST[inst]
    date = f"{day:%Y%m%d}"
    base = Path(cfg.RBSP_DIR).expanduser() / f"rbsp{probe}" / inst.lower()
    path = pick_local(base, f"*_{date}_v*.cdf")
    if path is not None:
        return path
    if not cfg.DOWNLOAD:
        warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: no local file in '{base}' "
                      "and DOWNLOAD is off: skipped.")
        return None
    dir_url = f"{RBSP_BASE_URL}/rbsp{probe}/l3/ect/{spec['subdir']}/{day:%Y}/"
    try:
        name = pick_remote(dir_url, rf"_{date}_v[\d.]+\.cdf$")
        if name is None:
            warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: no file for this day in {dir_url}")
            return None
        return http_download(dir_url + name, base / f"{day:%Y}" / name)
    except Exception as err:
        warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: download from {dir_url} failed "
                      f"({type(err).__name__}: {err}).")
        return None


def one_d(a):
    """Energy / pitch-angle table -> 1-D (median over time if stored per record)."""
    a = np.asarray(a, dtype=float)
    a = np.where(np.isfinite(a) & (a > -1e20), a, np.nan)
    if a.ndim >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(a.reshape(a.shape[0], -1), axis=0)
    return a.ravel()


def to_tea(F, nt, ne, na):
    """Reorder a flux array to [time, energy, alpha] using the known sizes."""
    F = np.asarray(F, dtype=float)
    if F.ndim != 3 or F.shape[0] != nt:
        raise ValueError(f"flux array has shape {F.shape}; expected time axis of length {nt} first.")
    s1, s2 = F.shape[1:]
    if (s1, s2) == (ne, na):
        return F
    if (s1, s2) == (na, ne):
        return np.swapaxes(F, 1, 2)
    raise ValueError(f"flux array shape {F.shape} does not match {nt} times, {ne} energies, {na} pitch angles.")


def read_rbsp_file(path, inst, probe, cfg):
    """
    Read one ECT L3 file of ONE probe.  Returns {panel label: DataFrame} for every
    requested channel of `inst`, indexed by time, with columns
    L, flux [1/(s cm2 sr MeV)], probe, E_keV.
    RBSP_BIN_S = 0 -> native samples; > 0 -> median per time bin (this probe only).
    """
    spec = RBSP_INST[inst]
    targets = [e for i, e in cfg.RBSP_CHANNELS if str(i).upper() == inst]
    flux_names = tuple(cfg.MAGEIS_FLUX_VARS) if spec["flux"] is None else spec["flux"]
    out = {}
    with CdfFile(path) as f:
        names = f.names()
        fname = next((n for n in flux_names if n in names), None)
        lname = next((n for n in spec["lvar"] if n in names), None)
        for need, what in ((fname, f"flux variable (one of {flux_names})"),
                           (lname, f"L variable (one of {spec['lvar']})"),
                           (spec["epoch"] if spec["epoch"] in names else None, f"'{spec['epoch']}'"),
                           (spec["energy"] if spec["energy"] in names else None, f"'{spec['energy']}'"),
                           (spec["alpha"] if spec["alpha"] in names else None, f"'{spec['alpha']}'")):
            if need is None:
                raise KeyError(f"{Path(path).name}: missing {what}.  Variables in the file: {names}")
        t = f.time(spec["epoch"])
        # Energy table [keV].  HOPE stores it PER RECORD and it changes with the
        # instrument mode (3 tables in a day): channel index i is NOT the same
        # energy in every record, so the channel is chosen record by record.
        Eraw = np.asarray(f.var(spec["energy"]), dtype=float) * spec["escale"]
        Eraw = np.where(np.isfinite(Eraw) & (Eraw > 0), Eraw, np.nan)
        if Eraw.ndim == 1:
            E2 = np.broadcast_to(Eraw, (len(t), Eraw.size))
        else:
            E2 = Eraw.reshape(Eraw.shape[0], -1)
            if E2.shape[0] != len(t):
                raise ValueError(f"{Path(path).name}: energy table has {E2.shape[0]} records, "
                                 f"time axis has {len(t)}.")
        A = one_d(f.var(spec["alpha"]))                              # deg
        F = to_tea(f.var(fname), len(t), E2.shape[1], len(A))
        Lv = np.asarray(f.var(lname), dtype=float)
        ldesc = f.catdesc(lname)
    if Lv.ndim > 1:
        warnings.warn(f"{Path(path).name}: '{lname}' has shape {Lv.shape}; using its first column.")
        Lv = Lv.reshape(Lv.shape[0], -1)[:, 0]
    if len(Lv) != len(t):
        raise ValueError(f"{Path(path).name}: '{lname}' has {len(Lv)} values but the time axis has {len(t)}.")
    Lv = np.where(np.isfinite(Lv) & (Lv > 0) & (Lv < 50), Lv, np.nan)   # fill = -1e31

    okA = np.isfinite(A) & (A >= 0) & (A <= 180)
    sel = okA & (np.abs(A - cfg.RBSP_PA_CENTER) <= cfg.RBSP_PA_HALF)
    if not sel.any():
        sel = np.zeros(len(A), dtype=bool)
        sel[int(np.argmin(np.where(okA, np.abs(A - cfg.RBSP_PA_CENTER), np.inf)))] = True
    pa_used = A[sel]

    inside = (t >= cfg.START) & (t < cfg.END)
    rows = np.arange(len(t))
    Efinite = np.where(np.isfinite(E2), E2, np.inf)
    for e_t in targets:
        label = rbsp_label(inst, e_t)
        ie = np.argmin(np.abs(Efinite - e_t), axis=1)                 # channel per record
        e_rec = E2[rows, ie]                                          # its energy [keV]
        ok_e = np.isfinite(e_rec) & (np.abs(e_rec - e_t) / e_t <= cfg.RBSP_E_TOL)
        if not ok_e.any():
            warnings.warn(f"{label}, RBSP-{probe.upper()}: no channel within "
                          f"{100 * cfg.RBSP_E_TOL:.0f}% of {e_t:g} keV: skipped.")
            continue
        sub = F[rows, ie, :][:, sel]                                  # [time, pitch bins used]
        valid = np.isfinite(sub) & (sub > 0) & (sub < 1e20)          # fill = -1e31
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f1 = np.nanmean(np.where(valid, sub, np.nan), axis=1) * 1.0e3   # /keV -> /MeV
        f1[~ok_e] = np.nan
        d = pd.DataFrame({"time": t, "L": Lv, "flux": f1, "E_keV": e_rec})[inside]
        d = d.dropna(subset=["L", "flux"])
        if d.empty:
            continue
        if cfg.RBSP_BIN_S and cfg.RBSP_BIN_S > 0:
            g = d.groupby(d["time"].dt.floor(f"{int(cfg.RBSP_BIN_S)}s"))
            b = pd.DataFrame({"L": g["L"].median(), "flux": g["flux"].median(),
                              "E_keV": g["E_keV"].median()})
            b.index = b.index + pd.Timedelta(seconds=cfg.RBSP_BIN_S / 2.0)
        else:
            b = d.set_index("time")[["L", "flux", "E_keV"]]         # native samples
        b.index.name = "time"
        b["probe"] = probe.upper()
        out[label] = b
        tag = (label, probe)
        if tag not in _RBSP_PRINTED:                                 # print once per run
            _RBSP_PRINTED.add(tag)
            used = pd.Series(np.round(e_rec[ok_e], 2)).value_counts().to_dict()
            print(f"  {label} RBSP-{probe.upper()}: energy used per record (keV: n records) {used}, "
                  f"flux var '{fname}', pitch bins (deg) {np.round(pa_used, 1).tolist()}, "
                  f"L var '{lname}' ({ldesc})")
    return out


def load_rbsp(cfg):
    """
    Download (if needed) and read all Van Allen Probes channels for [START, END).
    Returns {panel label: {probe 'A'/'B': DataFrame}}: the probes are kept apart.
    """
    insts = sorted({str(i).upper() for i, _ in cfg.RBSP_CHANNELS})
    for i in insts:
        if i not in RBSP_INST:
            raise ValueError(f"Unknown RBSP instrument {i!r}; use 'HOPE' or 'MAGEIS'.")
    labels = [rbsp_label(i, e) for i, e in cfg.RBSP_CHANNELS]
    parts = {lab: {} for lab in labels}
    day = datetime(cfg.START.year, cfg.START.month, cfg.START.day)
    last = cfg.END - timedelta(seconds=1)
    last = datetime(last.year, last.month, last.day)
    res_txt = (f"{cfg.RBSP_BIN_S} s bins per probe" if cfg.RBSP_BIN_S and cfg.RBSP_BIN_S > 0
               else "native resolution")
    print(f"Van Allen Probes {[p.upper() for p in cfg.RBSP_PROBES]} | "
          f"{', '.join(insts)} | {res_txt} | files in {cfg.RBSP_DIR}")
    missing = []
    while day <= last:
        for probe in cfg.RBSP_PROBES:
            for inst in insts:
                path = get_rbsp_file(cfg, probe, inst, day)
                if path is None:
                    missing.append(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}")
                    continue
                try:
                    res = read_rbsp_file(path, inst, probe, cfg)
                except Exception as err:
                    warnings.warn(f"RBSP-{probe.upper()} {inst} {day:%Y-%m-%d}: could not read "
                                  f"'{path}' ({type(err).__name__}: {err})")
                    continue
                for lab, d in res.items():
                    parts[lab].setdefault(probe.upper(), []).append(d)
        day += timedelta(days=1)
    if missing:
        warnings.warn("NO Van Allen file for: " + ", ".join(missing) +
                      "  -> these days are a GAP in the figure.  Run again (downloads are "
                      "retried) or check the files in RBSP_DIR.")
    out = {}
    for lab in labels:
        if not parts[lab]:
            warnings.warn(f"{lab}: no Van Allen data for this period.")
            continue
        out[lab] = {pr: pd.concat(lst).sort_index() for pr, lst in sorted(parts[lab].items())}
        counts = {pr: len(d) for pr, d in out[lab].items()}
        print(f"  {lab}: samples per probe {counts}")
    return out


#%%
# =============================================================================
# SECTION 7 - SYM-H (OMNI HRO 1 min, CDAWeb)
# =============================================================================
OMNI_URL = "https://cdaweb.gsfc.nasa.gov/istp_public/data/omni/hro_1min"


def get_omni_file(cfg, year, month):
    """Local path of the OMNI HRO 1-min monthly CDF; downloads it when missing."""
    stem = f"omni_hro_1min_{year}{month:02d}01"
    path = pick_local(cfg.OMNI_DIR, f"{stem}_v*.cdf")
    if path is not None:
        return path
    if not cfg.DOWNLOAD:
        warnings.warn(f"OMNI {year}-{month:02d}: no local file in '{cfg.OMNI_DIR}' and DOWNLOAD is off.")
        return None
    dir_url = f"{OMNI_URL}/{year}/"
    try:
        try:
            name = pick_remote(dir_url, rf"{stem}_v[\d.]+\.cdf$") or f"{stem}_v01.cdf"
        except Exception:
            name = f"{stem}_v01.cdf"
        return http_download(dir_url + name, Path(cfg.OMNI_DIR).expanduser() / name)
    except Exception as err:
        warnings.warn(f"OMNI {year}-{month:02d}: download from {dir_url} failed "
                      f"({type(err).__name__}: {err}).")
        return None


def load_symh(cfg):
    """SYM-H [nT] as a pandas Series (index = UTC time) for [START, END)."""
    months = []
    cur = datetime(cfg.START.year, cfg.START.month, 1)
    last = cfg.END - timedelta(seconds=1)
    while cur <= last:
        months.append((cur.year, cur.month))
        cur = datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    print(f"SYM-H (OMNI HRO 1 min) | months {['%d-%02d' % ym for ym in months]} | files in {cfg.OMNI_DIR}")
    parts = []
    for y, m in months:
        path = get_omni_file(cfg, y, m)
        if path is None:
            continue
        try:
            with CdfFile(path) as f:
                names = f.names()
                low = {n.lower().replace("-", "_"): n for n in names}
                vname = low.get("sym_h") or low.get("symh")
                ename = "Epoch" if "Epoch" in names else next((n for n in names if n.lower() == "epoch"), None)
                if vname is None or ename is None:
                    raise KeyError(f"no SYM_H / Epoch variable in {Path(path).name}; variables: {names}")
                tt = f.time(ename)
                v = np.asarray(f.var(vname), dtype=float).ravel()
            v = np.where(np.isfinite(v) & (np.abs(v) < 9999.0), v, np.nan)   # OMNI fill = 99999
            parts.append(pd.Series(v, index=tt, name="SYM_H"))
        except Exception as err:
            warnings.warn(f"OMNI {y}-{m:02d}: could not read '{path}' ({type(err).__name__}: {err})")
    if not parts:
        warnings.warn("No SYM-H data could be read: the SYM-H panel is omitted.")
        return None
    s = pd.concat(parts).sort_index()
    s = s[(s.index >= cfg.START) & (s.index < cfg.END)]
    s.index.name = "time"
    print(f"  SYM-H: {int(s.notna().sum())} valid minutes, min = {s.min():.0f} nT, "
          f"max = {s.max():.0f} nT")
    return s


#%%
# =============================================================================
# SECTION 8 - PLOT
# =============================================================================
def grid_L_time(df, col, ycol, cfg, lmin, lmax):
    """Median of `col` in (L, time) cells (PROBA-V only)."""
    step_s = cfg.TIME_BIN_H * 3600.0
    n_t = int(np.ceil((cfg.END - cfg.START).total_seconds() / step_s))
    edges_t = [cfg.START + timedelta(seconds=k * step_s) for k in range(n_t + 1)]
    edges_L = np.arange(lmin, lmax + 1e-9, cfg.L_BIN)
    n_L = len(edges_L) - 1

    secs = np.asarray((df.index - cfg.START).total_seconds(), dtype=float)
    ti = np.floor(secs / step_s).astype(int)
    li = np.floor((df[ycol].to_numpy(float) - lmin) / cfg.L_BIN)
    f = df[col].to_numpy(float)
    ok = np.isfinite(li) & np.isfinite(f) & (ti >= 0) & (ti < n_t)
    li = np.where(ok, li, -1).astype(int)
    ok &= (li >= 0) & (li < n_L)

    Z = np.full((n_L, n_t), np.nan)
    if ok.any():
        med = pd.DataFrame({"li": li[ok], "ti": ti[ok], "f": f[ok]}).groupby(["li", "ti"])["f"].median()
        Z[med.index.get_level_values(0), med.index.get_level_values(1)] = med.to_numpy()
    return edges_t, edges_L, Z


def build_panels(df, rbsp, cfg, field_label):
    """
    Flux panels, top to bottom: Van Allen Probes (config order), then PROBA-V.
    Van Allen panels carry `series` = {probe: DataFrame} (one series per probe);
    PROBA-V panels carry `series` = {"": DataFrame}.
    """
    panels = []
    for inst, e_t in cfg.RBSP_CHANNELS:
        lab = rbsp_label(inst, e_t)
        by_probe = (rbsp or {}).get(lab)
        if not by_probe:
            continue
        cent_txt = ", ".join(f"{pr}: {d['E_keV'].median():.3g}" for pr, d in by_probe.items())
        res = (f"{cfg.RBSP_BIN_S} s" if cfg.RBSP_BIN_S and cfg.RBSP_BIN_S > 0 else "native")
        name = "HOPE" if str(inst).upper() == "HOPE" else "MagEIS"
        panels.append(dict(kind="rbsp", key=lab, side=f"{e_t:g} keV {name}",
                           title=f"Van Allen Probes  {lab}   (centroid {cent_txt} keV)",
                           series=by_probe, ycol="L", fcol="flux", ylabel="L", contam=False,
                           size=cfg.SCATTER_S_RBSP, n_unit=f"samples, {res}"))
    ycol, ylabel, _tag = axis_info(cfg, field_label)
    for label, _col in cfg.CHANNELS:
        panels.append(dict(kind="probav", key=f"PROBA-V {label}", side=f"{label} PROBA-V", title=f"PROBA-V/EPT  {label}", series={"": df},
                           ycol=ycol, fcol=ch_name(label), ylabel=ylabel, contam=True,
                           size=cfg.SCATTER_S, n_unit=f"bins of {cfg.BIN_S} s"))
    return panels


def plot_stack(df, rbsp, symh, cfg, field_label, title):
    """Main figure with every font = cfg.FONT_SIZE (see _plot_stack)."""
    fs = cfg.FONT_SIZE
    with plt.rc_context({"font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
                         "xtick.labelsize": fs, "ytick.labelsize": fs, "legend.fontsize": fs}):
        return _plot_stack(df, rbsp, symh, cfg, field_label, title)


def _plot_stack(df, rbsp, symh, cfg, field_label, title):
    """
    One figure: [SYM-H] + one flux panel per channel, shared time axis.
    x = time, y = L, color = flux (log).  Van Allen panels: one scatter series per
    probe (own marker), never merged.
    """
    _ycol, _ylabel, tag = axis_info(cfg, field_label)
    mode = str(cfg.PLOT_MODE).strip().upper()
    if mode not in ("SCATTER", "GRID"):
        raise ValueError(f"PLOT_MODE must be 'SCATTER' or 'GRID' (got {cfg.PLOT_MODE!r}).")
    markers = dict(cfg.RBSP_MARKERS)
    panels = build_panels(df, rbsp, cfg, field_label)
    has_sym = symh is not None and len(symh) > 0
    nrows = len(panels) + int(has_sym)
    ratios = ([cfg.SYMH_H / cfg.PANEL_H] if has_sym else []) + [1.0] * len(panels)
    height = cfg.PANEL_H * len(panels) + (cfg.SYMH_H if has_sym else 0.0) + 0.6

    fig = plt.figure(figsize=(cfg.FIG_W, height), constrained_layout=True)
    gs = fig.add_gridspec(nrows, 2, width_ratios=[1.0, 0.015], height_ratios=ratios)
    axes, caxes = [], []
    for i in range(nrows):
        axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None))
        caxes.append(fig.add_subplot(gs[i, 1]))
    cmap = plt.get_cmap(cfg.CMAP).copy()
    cmap.set_bad("0.88")
    x0, x1 = mdates.date2num(cfg.START), mdates.date2num(cfg.END)

    k = 0
    if has_sym:
        ax, cax = axes[0], caxes[0]
        cax.axis("off")
        ax.plot(mdates.date2num(symh.index.to_pydatetime()), symh.to_numpy(float),
                color="k", lw=0.8)
        ax.axhline(0.0, color="0.5", lw=0.6)
        ax.set_ylabel("SYM-H\n[nT]", fontsize=cfg.YLABEL_SIZE)
        ax.set_ylim(*SYMH_LIMITS)                    # None = automatic
        ax.grid(alpha=0.25, lw=0.4)
        k = 1

    def clean(p, lmin, lmax):
        """Valid (L, flux) of each series of panel p inside [lmin, lmax] (probes kept apart)."""
        out = {}
        for key, data in p["series"].items():
            d = data[[p["ycol"], p["fcol"]]].dropna()
            d = d[(d[p["ycol"]] >= lmin) & (d[p["ycol"]] <= lmax)]
            if not d.empty:
                out[key] = d
        return out

    def log10f(x):
        x = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, np.log10(x), np.nan)

    # common color scale (log10) for the panels without their own "flux" limits
    shared = [p for p in panels if panel_limits(p["key"])[2] is None]
    allf = [log10f(d[p["fcol"]]) for p in shared
            for d in clean(p, *panel_limits(p["key"])[:2]).values()]
    allf = np.concatenate(allf) if allf else np.array([np.nan])
    cmin, cmax = COMMON_FLUX_LOG
    common = (cmin if cmin is not None else float(np.nanpercentile(allf, FLUX_AUTO_PCT[0])),
              cmax if cmax is not None else float(np.nanpercentile(allf, FLUX_AUTO_PCT[1])))
    if shared:
        print(f"  common log10 color scale {common[0]:.2f} - {common[1]:.2f} for: "
              f"{[p['key'] for p in shared]}")

    for ax, cax, p in zip(axes[k:], caxes[k:], panels):
        # clean data of each series separately (one per probe for the Van Allen panels)
        lmin, lmax, own = panel_limits(p["key"])
        vmin_cfg, vmax_cfg = own if own is not None else common
        series = clean(p, lmin, lmax)
        is_grid = (mode == "GRID" and p["kind"] == "probav")
        ax.set_facecolor("0.88" if is_grid else "0.93")
        ax.set_ylim(lmin, lmax)
        ax.set_ylabel(p["ylabel"], labelpad=2, fontsize=cfg.YLABEL_SIZE)   # "L", close to the axis
        ax.annotate(p["side"], xy=(0, 0.5), xycoords="axes fraction",   # panel name, further left
                    xytext=(-cfg.SIDE_LABEL_PAD, 0), textcoords="offset points",
                    rotation=90, ha="right", va="center", fontsize=cfg.YLABEL_SIZE)
        ax.grid(alpha=0.25, lw=0.4)
        if not series:
            warnings.warn(f"{p['title']}: no valid ({p['ycol']}, flux) point to plot.")
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")
            cax.axis("off")
            continue

        # one color scale per panel (shared by the probes so colors are comparable)
        fin = np.concatenate([log10f(d[p["fcol"]]) for d in series.values()])   # log10 flux
        vmin = vmin_cfg if vmin_cfg is not None else np.nanpercentile(fin, FLUX_AUTO_PCT[0])
        vmax = vmax_cfg if vmax_cfg is not None else np.nanpercentile(fin, FLUX_AUTO_PCT[1])
        if not vmax > vmin:
            vmin, vmax = np.nanmin(fin) - 0.5, np.nanmax(fin) + 0.5
        norm = Normalize(vmin=vmin, vmax=vmax)
        n_lo, n_hi = int((fin < vmin).sum()), int((fin > vmax).sum())
        print(f"  [{p['key']}] L axis {lmin:g}-{lmax:g} | data log10 flux {np.nanmin(fin):.2f} - "
              f"{np.nanmax(fin):.2f} | color scale {vmin:.2f} - {vmax:.2f} "
              f"({'own' if own is not None else 'common'}) | "
              f"above vmax (saturated): {n_hi} ({100 * n_hi / len(fin):.1f}%), "
              f"below vmin: {n_lo} ({100 * n_lo / len(fin):.1f}%)")

        pc = None
        if is_grid:
            edges_t, edges_L, Z = grid_L_time(p["series"][""], p["fcol"], p["ycol"], cfg, lmin, lmax)
            pc = ax.pcolormesh(mdates.date2num(edges_t), edges_L, np.ma.masked_invalid(log10f(Z)),
                               cmap=cmap, norm=norm, shading="flat")
        else:
            for key, d in series.items():
                x = mdates.date2num(d.index.to_pydatetime())
                pc = ax.scatter(x, d[p["ycol"]].to_numpy(float), c=log10f(d[p["fcol"]]),
                                s=p["size"], marker=markers.get(key, "o"), cmap=cmap, norm=norm,
                                linewidths=0, rasterized=True)

        if p["kind"] == "rbsp" and len(series) > 1:     # legend only with both probes
            handles = [Line2D([], [], ls="none", marker=markers.get(key, "o"), color="k",
                              markersize=5, label=f"RBSP-{key}  (N = {len(d)})")
                       for key, d in series.items()]
            ax.legend(handles=handles, loc="upper right", framealpha=0.8)
        n_txt = " + ".join(f"{key or 'PROBA-V'}: {len(d)}" for key, d in series.items())

        cb = fig.colorbar(pc, cax=cax)                  # rectangular ends
        cb.set_label("log$_{10}$ Flux\n[cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$]")
        if p["contam"] and cfg.L_CONTAM_LINE is not None and lmin < cfg.L_CONTAM_LINE < lmax:
            ax.axhline(cfg.L_CONTAM_LINE, color="k", ls="--", lw=0.8)
            ax.text(0.995, (cfg.L_CONTAM_LINE - lmin) / (lmax - lmin) - 0.02,
                    "below: likely proton contamination", transform=ax.transAxes,
                    ha="right", va="top")
        print(f"  [{p['key']}] N = {n_txt} {p['n_unit']}")

    # ---- event lines through every panel + their meaning at the top ----
    legend_txt = []
    for tag, desc, when in EVENT_LINES:
        if isinstance(when, str) and when.upper() == "SYMH_MIN":
            if not has_sym or symh.notna().sum() == 0:
                warnings.warn(f"{tag}: no SYM-H data to find its minimum: line skipped.")
                continue
            when = symh.idxmin().to_pydatetime()
            desc = f"{desc}, {symh.min():.0f} nT"
        xe = mdates.date2num(when)
        if not (x0 <= xe <= x1):
            warnings.warn(f"{tag} {when}: outside the plotted period: line skipped.")
            continue
        for ax in axes:
            ax.axvline(xe, zorder=5, **EVENT_LINE_STYLE)
        axes[0].text(xe, 1.02, tag, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontweight="bold")
        legend_txt.append(f"{tag} {desc}: {when:%d %b %H:%M} UT")
        print(f"  event line {tag}: {when:%Y-%m-%d %H:%M} UT  ({desc})")
    if legend_txt:
        fig.suptitle("\n".join(legend_txt), fontsize=cfg.FONT_SIZE)     # one line per event

    axes[0].set_xlim(x0, x1)
    loc = mdates.AutoDateLocator()
    axes[-1].xaxis_date()
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes[-1].set_xlabel("UTC")
    for ax in axes[:-1]:
        ax.label_outer()
    extra = (f"PROBA-V gridded {cfg.TIME_BIN_H:g} h x {cfg.L_BIN:g} L" if mode == "GRID"
             else "scatter of samples")
    sub = f"PROBA-V  {tag}"
    if rbsp:
        sub += (f"   |   Van Allen Probes {'+'.join(p.upper() for p in cfg.RBSP_PROBES)} "
                f"(separate series): L from the ECT files (McIlwain, IGRF+OP77Q, 90 deg), "
                f"flux at {cfg.RBSP_PA_CENTER:g}+/-{cfg.RBSP_PA_HALF:g} deg")
    print(f"  {title} | {extra} | {sub}")                  # (no figure title)
    return fig


def plot_validity(df, cfg, field_label):
    """Diagnostic: where (lon x lat) are Lm (IRBEM) and L of the EPT file valid or NaN."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, constrained_layout=True)
    for ax, (col, name) in zip(axes, (("L_m", "Lm (IRBEM)"), ("L_file", "L (EPT file)"))):
        ok = df[col].notna()
        ax.scatter(df["lon"][~ok], df["lat"][~ok], s=5, c="0.7", linewidths=0,
                   label=f"{name} NaN ({int((~ok).sum())})")
        ax.scatter(df["lon"][ok], df["lat"][ok], s=5, c="tab:red", linewidths=0,
                   label=f"{name} valid ({int(ok.sum())})")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Geographic longitude [deg]")
        ax.set_title(f"{name} validity along the PROBA-V orbit", loc="left", fontsize=11)
        ax.grid(alpha=0.3, lw=0.4)
        ax.legend(loc="lower left", markerscale=3, fontsize=9)
    axes[0].set_ylabel("Geographic latitude [deg]")
    fig.suptitle(f"{field_label}, {method_key(cfg)}, alpha = {cfg.LSTAR_ALPHA_DEG:g} deg   |   "
                 f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}", fontsize=12)
    return fig


#%%
# =============================================================================
# SECTION 9 - MAIN
# =============================================================================
def parse_args(cfg):
    p = argparse.ArgumentParser(description="PROBA-V/EPT + Van Allen Probes electron flux in L-time, with SYM-H")
    p.add_argument("--start", help="UTC, e.g. 2015-06-22 or 2015-06-22T06:00")
    p.add_argument("--end", help="UTC (exclusive)")
    p.add_argument("--data-dir", help="folder with the EPT L1d files (PROBAV_DIR)")
    p.add_argument("--rbsp-dir", help="folder for the Van Allen Probes CDF files (RBSP_DIR)")
    p.add_argument("--omni-dir", help="folder for the OMNI CDF files (OMNI_DIR)")
    p.add_argument("--no-rbsp", action="store_true", help="do not plot the Van Allen Probes")
    p.add_argument("--no-symh", action="store_true", help="do not plot SYM-H")
    p.add_argument("--no-download", action="store_true", help="never download: use local files only")
    p.add_argument("--rbsp-bin-s", type=int, help="Van Allen time bin per probe, s (0 = native samples)")
    p.add_argument("--l-axis", help="PROBA-V y axis: LM (default, McIlwain from IRBEM), LI (EPT file) or LSTAR")
    p.add_argument("--lstar-method", help="EQUATORIAL (default) or LOCAL")
    p.add_argument("--plot-mode", help="SCATTER or GRID (GRID applies to PROBA-V only)")
    p.add_argument("--chi2-max", type=float, help="discard samples with e-Chi2 >= this value")
    p.add_argument("--lstar-field", help="IGRF or EXTERNAL")
    p.add_argument("--model", help="external field model (T89, T96, T01, T01STORM, T05)")
    p.add_argument("--bin-s", type=int, help="time bin of the PROBA-V DataFrame, seconds")
    p.add_argument("--output", help="output file name")
    p.add_argument("--no-diag", action="store_true", help="do not make the validity map")
    p.add_argument("--no-show", action="store_true", help="do not open the figure window")
    a, _unknown = p.parse_known_args()      # ignores extra args (Jupyter/Spyder)
    if a.start:
        cfg = replace(cfg, START=datetime.fromisoformat(a.start))
    if a.end:
        cfg = replace(cfg, END=datetime.fromisoformat(a.end))
    if a.data_dir:
        cfg = replace(cfg, PROBAV_DIR=a.data_dir)
    if a.rbsp_dir:
        cfg = replace(cfg, RBSP_DIR=a.rbsp_dir)
    if a.omni_dir:
        cfg = replace(cfg, OMNI_DIR=a.omni_dir)
    if a.no_rbsp:
        cfg = replace(cfg, RBSP_ON=False)
    if a.no_symh:
        cfg = replace(cfg, SYMH_ON=False)
    if a.no_download:
        cfg = replace(cfg, DOWNLOAD=False)
    if a.rbsp_bin_s is not None:
        cfg = replace(cfg, RBSP_BIN_S=a.rbsp_bin_s)
    if a.l_axis:
        cfg = replace(cfg, L_AXIS=a.l_axis.strip().upper())
    if a.lstar_method:
        cfg = replace(cfg, LSTAR_METHOD=a.lstar_method.strip().upper())
    if a.plot_mode:
        cfg = replace(cfg, PLOT_MODE=a.plot_mode.strip().upper())
    if a.chi2_max is not None:
        cfg = replace(cfg, CHI2_MAX=a.chi2_max)
    if a.lstar_field:
        cfg = replace(cfg, LSTAR_FIELD=a.lstar_field.strip().upper())
    if a.model:
        cfg = replace(cfg, EXTERNAL_MODEL=a.model.strip().upper())
    if a.bin_s:
        cfg = replace(cfg, BIN_S=a.bin_s)
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.no_diag:
        cfg = replace(cfg, DIAG=False)
    if a.no_show:
        cfg = replace(cfg, SHOW=False)
    return cfg


def main():
    cfg = parse_args(Config())
    mcfg = MapConfig(EXTERNAL_MODEL=cfg.EXTERNAL_MODEL, LSTAR_FIELD=cfg.LSTAR_FIELD,
                     QD_DIR=cfg.QD_DIR, CACHE_DIR=cfg.CACHE_DIR)
    lstar_ext_model(mcfg)                   # validates LSTAR_FIELD before any work
    field_label = lstar_field_label(mcfg)
    method_key(cfg)                         # validates LSTAR_METHOD before any work
    axis_info(cfg, field_label)             # validates L_AXIS before any work
    if cfg.RBSP_ON and str(cfg.L_AXIS).upper() == "LSTAR":
        warnings.warn("L_AXIS is LSTAR: the PROBA-V panels use L* but the Van Allen panels use L.")

    print(f"PROBA-V/EPT | {cfg.START:%Y-%m-%d %H:%M} -> {cfg.END:%Y-%m-%d %H:%M} UTC")
    raw = load_proba_v(cfg)
    df = bin_proba_v(raw, cfg)
    df = add_lstar(df, cfg, mcfg)

    rbsp = load_rbsp(cfg) if cfg.RBSP_ON else {}
    symh = load_symh(cfg) if cfg.SYMH_ON else None

    out_dir = Path(cfg.OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    period = f"{cfg.START:%Y%m%d}_{cfg.END:%Y%m%d}"
    stem = f"vap_probav_L_{cfg.L_AXIS.lower()}_{period}"
    if cfg.SAVE_CSV:
        csv_path = out_dir / f"probav_ept_L_{cfg.L_AXIS.lower()}_{period}.csv"
        df.to_csv(csv_path)
        print(f"PROBA-V DataFrame saved: {csv_path.resolve()}")
        if rbsp:
            long = pd.concat([d.assign(channel=lab)
                              for lab, by_probe in rbsp.items() for d in by_probe.values()])
            long = long.rename(columns={"flux": "flux_per_MeV"})
            rpath = out_dir / f"rbsp_L_{period}.csv"
            long.to_csv(rpath)
            print(f"Van Allen DataFrame saved (column 'probe' = A/B): {rpath.resolve()}")
        if symh is not None:
            spath = out_dir / f"symh_{period}.csv"
            symh.to_csv(spath)
            print(f"SYM-H saved: {spath.resolve()}")
    print(df.head())

    if cfg.DIAG:
        figd = plot_validity(df, cfg, field_label)
        diag_path = out_dir / f"{stem}_validity.png"
        figd.savefig(diag_path, dpi=cfg.DPI, bbox_inches="tight")
        print(f"Validity map saved: {diag_path.resolve()}")

    fig = plot_stack(df, rbsp, symh, cfg, field_label,
                     f"{cfg.START:%Y-%m-%d} to {cfg.END:%Y-%m-%d}")
    fig_path = out_dir / (cfg.OUTPUT or f"{stem}.png")
    fig.savefig(fig_path, dpi=cfg.DPI, bbox_inches="tight")
    print(f"Figure saved successfully: {fig_path.resolve()}")
    if cfg.SHOW:
        plt.show()
    return df


if __name__ == "__main__":
    main()

# %%
