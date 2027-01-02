#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
global_field_map.py
===================
Global map of the total geomagnetic field intensity, with OPTIONAL independent
overlays:

    LAYER A  (PLOT_B)           total field intensity F (nT), IGRF
    LAYER M  (PLOT_LM)          McIlwain L (Lm) contour lines, IGRF only
    LAYER B  (PLOT_LSTAR)       L* contour lines (IGRF only OR with external field)
    LAYER C  (PLOT_FOOTPRINTS)  footprints of Van Allen Probes, THEMIS, PROBA-V
    LAYER D  (PLOT_PLASMAPAUSE) plasmapause line

Each layer is a separate function that only needs the map axes (`ax`) and the
configuration (`cfg`).  Switch layers on/off in SECTION 1 or from the command
line, e.g.:

    python global_field_map.py                       # default layers and date
                                                       (F at 820 km + McIlwain L)
    python global_field_map.py --layers B            # field intensity only
    python global_field_map.py --layers B,FOOT       # field + footprints
    python global_field_map.py --layers B,FOOT,PP --date 2015-03-17T12:00
    python global_field_map.py --layers B,LSTAR --lstar-field IGRF
    python global_field_map.py --layers B,LSTAR --lstar-field EXTERNAL --model T05
    python global_field_map.py --layers LSTAR --diagnose   # print L* / footpoint diagnostics

Required packages
-----------------
    always      : numpy, matplotlib, cartopy
    layer A     : ppigrf                      (pip install ppigrf)
    layers M,B,C,D: spacepy (with IRBEM)      (pip install spacepy)
    layer C     : sscws (THEMIS and Van Allen Probes ephemeris)  (pip install sscws)
                  sgp4  (PROBA-V from TLE)                       (pip install sgp4)

PROBA-V TLE file (Layer C)
--------------------------
PROBA-V positions come from a TLE file (Config.PROBAV_TLE_FILE).  If the file
does not exist, the script tries to create it automatically:

    1. Space-Track (historical TLEs around DATE, the right choice for past dates).
       Needs a free account.  The credentials are read from the environment
       variables SPACETRACK_USER / SPACETRACK_PASSWORD (set them in your shell, or
       in a notebook cell with os.environ[...] = ... BEFORE running the script).
       They are NOT stored in this file.
    2. Celestrak (CURRENT TLE only, no account).  Used as a fallback; it is saved
       as <name>_current.txt.  If its epoch is more than Config.TLE_MAX_GAP_DAYS
       away from DATE, PROBA-V is SKIPPED (instead of drawing a wrong position).

Delete the TLE file if you want it downloaded again.

Probe footprints (Layer C)
--------------------------
Every probe is drawn the same way:
    * a LINE with the track from DATE - TRACK_BEFORE_MIN to DATE + TRACK_AFTER_MIN
      (small dots mark each sample of the track);
    * a SYMBOL (circle = Van Allen Probes, square = THEMIS, star = PROBA-V) at
      the exact instant DATE.
Solid line = north footprint (or sub-satellite point), dashed line = south.
For each probe/hemisphere the script prints how many track points were valid.

Far from Earth (THEMIS) the external-field tracing can fail for some points.
With Config.FOOTPRINT_FALLBACK_IGRF = True, each failed point is traced again
with the internal field only (IGRF) and drawn as an OPEN circle; the printout
says how many points were filled this way and at which radial distance the
external-field tracing failed.

McIlwain L with IGRF only (Layer M)
-----------------------------------
Lm is computed by IRBEM at every point of a lat/lon grid at MAP_ALT_KM, for
particles mirroring at that point (local pitch angle 90 deg), with the internal
field only.  It changes only with the slow (yearly) variation of the IGRF, so one
map is valid for the whole month.  IRBEM returns Lm with a NEGATIVE sign where the
particle is in the loss cone; the value of L is the absolute value, used here.

L* with IGRF or with an external field (Layer B)
------------------------------------------------
    Config.LSTAR_FIELD = "IGRF"      internal field only (IRBEM extMag = '0').
                                     No OMNI2 / Qin-Denton data needed.
    Config.LSTAR_FIELD = "EXTERNAL"  IGRF + external model Config.EXTERNAL_MODEL.
    The field line tracing that places the L* contours on the map uses the
    same field as the L* calculation.
    L* is computed on an equatorial grid (radii in Config.LSTAR_R_LIST x MLT),
    one radius at a time (progress is printed, each radius is cached on disk).
    A contour is only drawn where its level lies inside the L* range of the grid.

Geomagnetic drivers (SECTION 2)
-------------------------------
IRBEM needs solar-wind / geomagnetic inputs to evaluate the external field.
This script picks the source automatically:

    * T01, T01STORM, T05 (=TS05)  -> Qin-Denton 1-minute daily files from the
      NASA CCMC/ISWA archive (Config.QD_BASE, years 1995-2019).  Files are
      downloaded once into Config.QD_DIR/YYYY/ and read directly by this script
      (no SpacePy omnidata.h5 and no spacepy.rc editing needed).
      The files are written in Fortran fixed-width format: when a number fills
      its whole field, it touches the next one (e.g. '12.663100.662').  The
      reader (read_qd_file) repairs these glued numbers.
    * T89, T96 -> OMNI2 hourly (omni2data.h5, downloaded once with
      spacepy.toolbox.update(omni2=True)), or Qin-Denton omnidata.h5 if it exists.
    * IGRF only (extMag '0') -> no driver data (dummy table of zeros).

The data are handed to IRBEM explicitly through the `omnivals` argument, so
IRBEM never tries to open a database that does not exist.

Imports of the heavy packages are done INSIDE the layer functions, so a
"field intensity only" run does not need spacepy/sscws/sgp4 installed.

All times are UTC.  Distances are in Earth radii (Re = 6371.2 km, as in IRBEM).
"""

#%%
# =============================================================================
# SECTION 0 - IMPORTS
# =============================================================================
import argparse
import hashlib
import http.cookiejar
import inspect
import json
import os
import pickle
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature

RE_KM = 6371.2   # Earth radius used by IRBEM

# ---- Space-Track credentials (used only to download historical PROBA-V TLEs) --
# Set them OUTSIDE this file, e.g. in the terminal:
#     export SPACETRACK_USER="you@example.com"
#     export SPACETRACK_PASSWORD="your-password"
# or in a notebook cell before running this script:
#     import os; os.environ["SPACETRACK_USER"] = "..."; os.environ["SPACETRACK_PASSWORD"] = "..."
# Never write the password in this file (it ends up in backups, chats, GitHub...).


#%%
# =============================================================================
# SECTION 1 - CONFIGURATION  (the only place you normally edit)
# =============================================================================
@dataclass
class Config:
    # ---- when ---------------------------------------------------------------
    # Default = St. Patrick's Day storm (17 Mar 2015): RBSP-A/B, THEMIS-A/D/E and
    # PROBA-V/EPT were all operating.  Overlap of all missions is roughly
    # May 2013 -> mid 2019 (see MISSION_WINDOWS below).
    DATE: datetime = datetime(2015, 6, 24, 9, 50)
    #Orbit 0: datetime(2015, 6, 22, 3, 15)
    #Orbit 1: datetime(2015, 6, 22, 12, 50)
    #Orbit 2: datetime(2015, 6, 23, 6, 35)
    #Orbit 3: datetime(2015, 6, 23, 15, 45)
    #Orbit 4: datetime(2015, 6, 24, 19, 30)

    # ---- layer switches (each layer is independent) -------------------------
    PLOT_B: bool = True              # Layer A: total field intensity
    PLOT_LM: bool = True             # Layer M: McIlwain L contours (IGRF only)
    PLOT_LSTAR: bool = False         # Layer B: L* contours (valid only at DATE)
    PLOT_FOOTPRINTS: bool = False    # Layer C: probe footprints
    PLOT_PLASMAPAUSE: bool = False   # Layer D: plasmapause

    # ---- map ----------------------------------------------------------------
    MAP_ALT_KM: float = 820.0       # altitude of the map surface (PROBA-V orbit; 0 = ground)
    GRID_STEP_DEG: float = 2.0      # lat/lon step for the field intensity grid
    PROJECTION: str = "PlateCarree" # "PlateCarree" or "Robinson"
    CMAP: str = "viridis"           #viridis, plasma, inferno, magma, cividis, coolwarm, RdYlBu_r
    B_LEVELS: int = 30              # number of filled-contour levels
    DRAW_COASTLINES: bool = True

    # ---- magnetic field models ----------------------------------------------
    # Internal field is always IGRF.  External field name as understood by
    # spacepy.irbempy: "T89" (Kp only), "T96", "T01", "T01STORM", "T05" (=TS05).
    # T89 / T96 use OMNI2 data.  T01 / T01STORM / T05 use the Qin-Denton 1-min
    # files downloaded from QD_BASE (see below).
    # This model is used by Layer C (footprints), Layer D (plasmapause) and by
    # Layer B (L*) when LSTAR_FIELD = "EXTERNAL".
    EXTERNAL_MODEL: str = "T05"

    # ---- Qin-Denton parameters (G1-G3, W1-W6, ...) --------------------------
    # Daily files QinDenton_YYYYMMDD_1min.txt, in QD_BASE/YYYY/MM/.
    QD_BASE: str = ("https://iswa.ccmc.gsfc.nasa.gov/iswa_data_tree/composite/"
                    "magnetosphere/Qin-Denton/1min")
    QD_DIR: str = "QinDenton"       # local folder; files are saved as QD_DIR/YYYY/<file>
    QD_TIMEOUT_S: int = 60          # download timeout [s]

    # ---- Layer M: McIlwain L (IGRF only) -------------------------------------
    LM_LEVELS: tuple = (1.2, 1.5, 2, 3, 4)
    LM_STEP_DEG: float = 1.0        # lat/lon step of the Lm grid

    # ---- Layer B: L* --------------------------------------------------------
    # Field used for L* (and for tracing the L* contours to the map surface):
    #   "IGRF"     -> internal field only (no external field, IRBEM extMag='0')
    #   "EXTERNAL" -> IGRF + EXTERNAL_MODEL
    LSTAR_FIELD: str = "EXTERNAL"
    LSTAR_LEVELS: tuple = (1.5, 2, 3, 4, 5, 6)   # L* = 1 is not attainable (see notes)
    # Explicit equatorial radii [Re] where L* is computed.  Denser at low R, where
    # the contours need it.  R <= 1 (centre/surface of the Earth) never gives a
    # valid L*.  Leave empty () to use LSTAR_R_GRID instead.
    # The grid MUST cover all LSTAR_LEVELS: with only (2, 3, 4) the levels 1.2 and
    # 1.5 (below the grid) and 4 (at its edge) have no contour.  Rows already
    # cached for other radii are reused.
    LSTAR_R_LIST: tuple = (1.05, 1.15, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
    LSTAR_R_GRID: tuple = (2.0, 7.0, 1.0)   # used only if LSTAR_R_LIST is empty
    LSTAR_MLT_STEP: float = 1.0     # 1.0-1.5 gives smoother lines (but is slower)
    # Quick test: LSTAR_R_LIST=(2.0, 3.0, 4.0, 5.0, 6.0) and LSTAR_MLT_STEP=3.0.
    # Smooth lines: LSTAR_MLT_STEP=1.0 or 1.5 (rows already cached for another
    # MLT step are recomputed; the cache is per radius AND per MLT step).

    # ---- Layer C: probes ----------------------------------------------------
    # THEMIS and PROBA-V removed from the map; add "THEMIS-A", "THEMIS-D",
    # "THEMIS-E" and/or "PROBA-V" back here to draw them again (their styles are
    # kept in PROBE_STYLE).
    PROBES: tuple = ("RBSP-A", "RBSP-B")
    TRACK_BEFORE_MIN: int = 30             # footprint track starts DATE - this
    TRACK_AFTER_MIN: int = 30              # footprint track ends   DATE + this
    # Time step of the track.  Must divide TRACK_BEFORE_MIN and TRACK_AFTER_MIN.
    # 2 min (instead of 5) gives a smoother line, which matters for the Van Allen
    # Probes: their footprints move slowly near apogee.
    TRACK_STEP_MIN: int = 2
    FOOTPRINT_HEMISPHERES: tuple = ("north", "south")
    # Drawing style of the tracks.
    TRACK_LW: float = 1.8                  # line width of the track
    TRACK_DOTS: bool = True                # small dot at every track sample
    MARKER_SIZE: float = 9.0               # symbol at DATE
    # If the tracing with the external field fails for a point, trace THAT POINT
    # again with the internal field only (IGRF).  Such points are drawn as open
    # circles and counted in the printout.  Far from Earth (THEMIS) this is only
    # a rough mapping: set False to leave those points blank instead.
    FOOTPRINT_FALLBACK_IGRF: bool = True
    # PROBA-V is a LEO satellite (~820 km): its "footprint" is basically its own
    # sub-satellite point.  True = plot sub-satellite point, False = trace along B.
    LEO_AS_SUBSATELLITE: bool = True
    PROBAV_TLE_FILE: str = "proba_v_tle.txt"  # TLEs of NORAD 39159
    PROBAV_NORAD: int = 39159
    # If the TLE file is missing: try to download it (Space-Track history if the
    # SPACETRACK_USER / SPACETRACK_PASSWORD environment variables are set,
    # otherwise the CURRENT TLE from Celestrak).
    AUTO_DOWNLOAD_TLE: bool = True
    TLE_WINDOW_DAYS: int = 7                  # Space-Track: DATE +- this many days
    TLE_TIMEOUT_S: int = 60
    # If the closest TLE is farther than this from DATE, PROBA-V is skipped
    # (an SGP4 position years away from the TLE epoch is meaningless).
    TLE_MAX_GAP_DAYS: float = 30.0

    # ---- Layer D: plasmapause -----------------------------------------------
    PP_MODEL: str = "M2002"         # "M2002", "CA1992" or "OBM2003" (stub, see Section 8)
    PP_MLT_STEP: float = 0.5

    # ---- output -------------------------------------------------------------
    # empty = Google Drive: .../ParticlePrecipitation-Results/figures/global_field_map
    # (see default_output_dir); or write any other folder here, e.g. "figures"
    OUTPUT_DIR: str = ""
    OUTPUT: str = ""                # file name; empty = automatic name, saved as .png and .pdf
    DPI: int = 300
    FONT_SIZE: float = 16.0         # EVERY text of the map (title, axes, colorbar, legend, L* labels)
    SHOW: bool = True               # show the figure window / notebook plot
    CACHE_DIR: str = ".map_cache"

    # ---- diagnostics --------------------------------------------------------
    # True = do not plot; print where the L* grid / footpoints / contour rings
    # have NaN or large jumps (use it to investigate gaps in the L* lines).
    DIAGNOSE_LSTAR: bool = False


# Style of each probe on the map (color, marker).
# Van Allen Probes: two blues (A = blue, B = light blue); PROBA-V: green.
# North footprint = solid line, south footprint = dashed line (same color).
PROBE_STYLE = {
    "RBSP-A":   dict(color="blue",        marker="o", source="ssc", sat="rbspa"),
    "RBSP-B":   dict(color="deepskyblue", marker="o", source="ssc", sat="rbspb"),
    "THEMIS-A": dict(color="magenta",     marker="s", source="ssc", sat="themisa"),
    "THEMIS-D": dict(color="deeppink",    marker="s", source="ssc", sat="themisd"),
    "THEMIS-E": dict(color="hotpink",     marker="s", source="ssc", sat="themise"),
    "PROBA-V":  dict(color="lime",        marker="*", source="tle", sat="39159"),
}

# Approximate periods with data (used only to WARN you).  Edit if you know better.
# Winant et al. (2023) give May 2013 - Oct 2019 as the RBSP + PROBA-V/EPT overlap;
# RBSP-B stopped earlier in 2019 than RBSP-A (check the exact day if it matters).
MISSION_WINDOWS = {
    "RBSP-A":   (datetime(2012, 9, 1),  datetime(2019, 10, 31)),
    "RBSP-B":   (datetime(2012, 9, 1),  datetime(2019, 7, 31)),
    "THEMIS-A": (datetime(2007, 2, 17), datetime(2100, 1, 1)),
    "THEMIS-D": (datetime(2007, 2, 17), datetime(2100, 1, 1)),
    "THEMIS-E": (datetime(2007, 2, 17), datetime(2100, 1, 1)),
    "PROBA-V":  (datetime(2013, 5, 21), datetime(2100, 1, 1)),
}

# External field models that need Qin-Denton parameters (G1-G3 / W1-W6),
# which OMNI2 does not contain.
QD_ONLY_MODELS = {"T01", "T01STORM", "T05"}

# Years available in the ISWA Qin-Denton 1-min archive.
QD_FIRST_YEAR, QD_LAST_YEAR = 1995, 2019

# IRBEM name for "no external field" (internal field only).
IRBEM_NO_EXTERNAL = "0"


def lstar_ext_model(cfg):
    """
    IRBEM `extMag` used by Layer B (L*): '0' (internal field = IGRF only) when
    cfg.LSTAR_FIELD == 'IGRF', otherwise cfg.EXTERNAL_MODEL.
    """
    mode = str(cfg.LSTAR_FIELD).strip().upper()
    if mode == "IGRF":
        return IRBEM_NO_EXTERNAL
    if mode in ("EXTERNAL", "EXT"):
        return cfg.EXTERNAL_MODEL
    raise ValueError(f"LSTAR_FIELD must be 'IGRF' or 'EXTERNAL', got '{cfg.LSTAR_FIELD}'")


def lstar_field_label(cfg):
    """Short text describing the field used for L* (for titles/legends)."""
    return "IGRF" if lstar_ext_model(cfg) == IRBEM_NO_EXTERNAL else f"IGRF+{cfg.EXTERNAL_MODEL}"


#%%

# =============================================================================
# SECTION 2 - GEOMAGNETIC DRIVERS  (shared input data)
# =============================================================================
def ensure_omni_data(cfg, needs_qd):
    """
    Decide which SpacePy driver database to use and make sure its file exists.
    (Used for T89/T96 and for the Kp/Dst of the plasmapause layer.  The
    Qin-Denton-only models T01/T01STORM/T05 do NOT go through here any more:
    see qd_omnivals().)

    needs_qd : True if the caller needs Qin-Denton-only parameters (G, W)
               from SpacePy's own database.

    Returns the `dbase` name for spacepy.omni.get_omni():
        'QDhourly'    if omnidata.h5 exists (Qin-Denton: works for every model)
        'OMNI2hourly' otherwise (T89/T96 only); omni2data.h5 is downloaded the
                      first time it is needed.
    """
    import spacepy
    data_dir = Path(spacepy.DOT_FLN) / "data"
    qd_file = data_dir / "omnidata.h5"
    omni2_file = data_dir / "omni2data.h5"

    if qd_file.exists():
        return "QDhourly"

    if needs_qd:
        raise RuntimeError(
            f"External model '{cfg.EXTERNAL_MODEL}' needs Qin-Denton parameters "
            f"(W1-W6 / G1-G3), but '{qd_file}' does not exist and SpacePy cannot "
            "download it right now (the old virbo.org server is offline). "
            "Use the ISWA Qin-Denton files (qd_omnivals) or EXTERNAL_MODEL = 'T89'/'T96'.")

    if not omni2_file.exists():
        import spacepy.toolbox as tb
        print("OMNI2 hourly data not found - downloading (only needed once)...")
        tb.update(omni2=True)
    if not omni2_file.exists():
        raise RuntimeError(f"OMNI2 download did not create '{omni2_file}'.")
    return "OMNI2hourly"


# The OMNI2 database uses CDAWeb variable names; IRBEM (via SpacePy's prep_irbem)
# looks for the short Qin-Denton names.  Map: IRBEM name -> OMNI2 name.
OMNI2_TO_IRBEM = {
    "Kp":    "Kp_index",           # Kp x 10 (0..90), same scale IRBEM uses
    "Dst":   "Dst_index",          # nT
    "dens":  "Ion_density",        # cm^-3
    "velo":  "Plasma_bulk_speed",  # km/s
    "Pdyn":  "Flow_pressure",      # nPa
    "ByIMF": "By_GSM",             # nT
    "BzIMF": "Bz_GSM",             # nT
}
# Values at or beyond these (in absolute value) are OMNI "no data" fill values.
OMNI2_FILL_LIMIT = {"Kp": 99, "Dst": 9999, "dens": 999, "velo": 9999,
                    "Pdyn": 99, "ByIMF": 999, "BzIMF": 999}

# Names of the columns SpacePy's prep_irbem asks for.
_IRBEM_DRIVER_NAMES = (["Kp", "Dst", "dens", "velo", "Pdyn", "ByIMF", "BzIMF"]
                       + ["G1", "G2", "G3"]
                       + [f"W{i}" for i in range(1, 7)]
                       + [f"Bz{i}" for i in range(1, 7)])


def _as_omnivals(d):
    """Wrap a plain dict as a SpacePy SpaceData (dict-like) when possible."""
    try:
        from spacepy.datamodel import SpaceData
        return SpaceData(d)
    except Exception:
        return d


def standardize_omni(od):
    """
    Make an OMNI2 result usable by IRBEM: add the short variable names
    (Kp, Dst, dens, velo, Pdyn, ByIMF, BzIMF) next to the original ones.
    Does nothing if they already exist (Qin-Denton database).
    Raises an error if any needed value is missing or is an OMNI fill value.
    """
    for new, old in OMNI2_TO_IRBEM.items():
        if new in od.keys():
            continue
        if old not in od.keys():
            raise KeyError(f"OMNI2 data has neither '{new}' nor '{old}'. "
                           f"Available: {list(od.keys())}")
        od[new] = np.asarray(od[old], dtype=float)
    # SpacePy's prep_irbem builds one input table for every model and asks for
    # the Qin-Denton columns (G1-G3, W1-W6, Bz1-Bz6) even for T89/T96, which do
    # not use them.  OMNI2 has none of them, so fill with zeros (ignored by
    # T89/T96).  Never valid for T01/T01STORM/T05 - those use qd_omnivals().
    n = len(np.atleast_1d(od["Kp"]))
    for name in ["G1", "G2", "G3"] + [f"W{i}" for i in range(1, 7)] + [f"Bz{i}" for i in range(1, 7)]:
        if name not in od.keys():
            od[name] = np.zeros(n)
    for name, limit in OMNI2_FILL_LIMIT.items():
        v = np.asarray(od[name], dtype=float)
        if (not np.all(np.isfinite(v))) or np.any(np.abs(v) >= limit):
            raise ValueError(f"OMNI2 '{name}' has missing/fill values around the "
                             f"requested time (values: {v[:5]}...). Pick another "
                             "date or check the omni2data.h5 download.")
    return od


def null_omnivals(n):
    """
    Dummy driver table (all zeros, `n` rows) for the internal-field-only case
    (extMag = '0').  IRBEM still wants the columns, but ignores their values
    when there is no external field.  No database is opened or downloaded.
    """
    return _as_omnivals({name: np.zeros(n) for name in _IRBEM_DRIVER_NAMES})


# ---- Qin-Denton 1-min files (NASA CCMC / ISWA) ------------------------------
# Column layout (after dropping column 0 = ISO date-time string), checked
# against the JSON header and a data row of QinDenton_20150317_1min.txt:
#   0 Year, 1 Month, 2 Day, 3 Hour, 4 Minute, 5 Second,
#   6 ByIMF, 7 BzIMF, 8 Vsw, 9 Den_P, 10 Pdyn, 11-13 G1-G3,
#   14-21 quality flags, 22 Kp, 23 akp3, 24 Dst, 25-30 Bz1-Bz6,
#   31-36 W1-W6, 37-42 W-status flags.
QD_NCOLS = 44   # columns in the file INCLUDING the ISO date-time column
QD_COLUMNS = {"ByIMF": 6, "BzIMF": 7, "velo": 8, "dens": 9, "Pdyn": 10,
              "G1": 11, "G2": 12, "G3": 13, "Kp": 22, "Dst": 24,
              **{f"Bz{i}": 24 + i for i in range(1, 7)},
              **{f"W{i}": 30 + i for i in range(1, 7)}}


def _qd_path(cfg, day):
    fn = f"QinDenton_{day:%Y%m%d}_1min.txt"
    return Path(cfg.QD_DIR).expanduser() / f"{day:%Y}" / fn, fn


def download_qd_day(cfg, day):
    """
    Return the local path of the Qin-Denton 1-min file of `day`, downloading it
    from cfg.QD_BASE/YYYY/MM/ the first time.
    """
    dest, fn = _qd_path(cfg, day)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = f"{cfg.QD_BASE.rstrip('/')}/{day:%Y}/{day:%m}/{fn}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=cfg.QD_TIMEOUT_S) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dest


# Fortran fixed-width output: a number that fills its whole field touches the
# next one, e.g. '12.663100.662' = '12.663' + '100.662'.  The W1-W6 values are
# written with 3 decimals, so one number = optional sign + digits + '.' + 3 digits.
_QD_NUMBER_RE = re.compile(r"[-+]?\d+\.\d{3}")


def _split_glued_token(tok):
    """
    Split a token that holds two (or more) numbers stuck together, e.g.
    '12.663100.662' -> ['12.663', '100.662'].  A token with fewer than two
    decimal points is returned unchanged.  If the token cannot be split
    unambiguously (the pieces do not rebuild the original text), it is
    returned unchanged and the caller will reject the row.
    """
    if tok.count(".") < 2:
        return [tok]
    parts = _QD_NUMBER_RE.findall(tok)
    if len(parts) >= 2 and "".join(parts) == tok:
        return parts
    return [tok]


# Parsed files are kept in memory: the same daily file is needed once per L*
# radius, and re-reading it would repeat the "glued numbers" warning every time.
_QD_FILE_CACHE = {}


def read_qd_file(path):
    """
    Read one Qin-Denton 1-min file.
    Returns (t, data): t = POSIX seconds (UTC, int64), data = (N, 43) float array
    with the columns listed in QD_COLUMNS.

    Robust to the fixed-width problem of these files: a row whose numbers are
    glued together (so it has fewer than QD_NCOLS whitespace-separated tokens)
    is repaired by _split_glued_token().  A row that still does not have
    QD_NCOLS tokens, or has text that is not a number, is skipped (a warning
    reports how many rows were repaired / skipped, once per file).  The 1-min
    series is interpolated afterwards, so a few missing minutes do not matter.
    """
    cache_key = str(Path(path).resolve())
    if cache_key in _QD_FILE_CACHE:
        return _QD_FILE_CACHE[cache_key]

    rows = []
    n_repaired = n_skipped = 0
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            repaired = False
            if len(tokens) != QD_NCOLS:
                fixed = []
                for tok in tokens:
                    fixed.extend(_split_glued_token(tok))
                tokens, repaired = fixed, True
            if len(tokens) != QD_NCOLS:
                n_skipped += 1
                continue
            try:
                values = [float(x) for x in tokens[1:]]     # drop ISO date-time
            except ValueError:
                n_skipped += 1
                continue
            rows.append(values)
            n_repaired += int(repaired)

    if n_repaired or n_skipped:
        warnings.warn(f"{Path(path).name}: {n_repaired} row(s) with glued numbers repaired, "
                      f"{n_skipped} unreadable row(s) skipped.")
    if not rows:
        raise ValueError(f"No valid data rows found in '{path}'")

    arr = np.array(rows, dtype=float)
    stamps = [datetime(int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]))
              for r in arr[:, :6]]
    t = np.array(stamps, dtype="datetime64[s]").astype("int64")
    _QD_FILE_CACHE[cache_key] = (t, arr)
    return t, arr


def qd_omnivals(cfg, ticks):
    """
    Driver values for T01/T01STORM/T05 from the ISWA Qin-Denton 1-min files,
    interpolated to `ticks`, in the dict-like format IRBEM (`omnivals=`) expects.
    The day(s) of `ticks` are required; the previous and next days are used when
    available (interpolation near midnight).
    """
    utc = [t.replace(tzinfo=None) for t in ticks.UTC]
    tt = np.array(utc, dtype="datetime64[s]").astype("int64")
    epoch = datetime(1970, 1, 1)
    first = epoch + timedelta(seconds=int(tt.min()))
    last = epoch + timedelta(seconds=int(tt.max()))
    d0 = datetime(first.year, first.month, first.day)
    d1 = datetime(last.year, last.month, last.day)
    if d0.year < QD_FIRST_YEAR or d1.year > QD_LAST_YEAR:
        raise ValueError(
            f"The ISWA Qin-Denton archive covers {QD_FIRST_YEAR}-{QD_LAST_YEAR}; "
            f"requested {d0:%Y-%m-%d}..{d1:%Y-%m-%d}. Use EXTERNAL_MODEL 'T96' "
            "(OMNI2) or LSTAR_FIELD = 'IGRF' for other dates.")

    required = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]
    optional = [d0 - timedelta(days=1), d1 + timedelta(days=1)]
    paths = []
    for day in required:
        try:
            paths.append(download_qd_day(cfg, day))
        except Exception as err:
            raise RuntimeError(
                f"Could not get the Qin-Denton file of {day:%Y-%m-%d} "
                f"({type(err).__name__}: {err}).  Check the internet connection, "
                f"or put the file by hand in '{_qd_path(cfg, day)[0]}'.") from err
    for day in optional:
        if QD_FIRST_YEAR <= day.year <= QD_LAST_YEAR:
            try:
                paths.append(download_qd_day(cfg, day))
            except Exception as err:
                warnings.warn(f"Qin-Denton file of {day:%Y-%m-%d} not available "
                              f"({type(err).__name__}); interpolating without it.")

    ts, rows = zip(*(read_qd_file(p) for p in paths))
    t = np.concatenate(ts)
    data = np.vstack(rows)
    order = np.argsort(t, kind="stable")
    t, data = t[order], data[order]
    t, keep = np.unique(t, return_index=True)
    data = data[keep]
    # files go from 00:00 to 23:59: the last minute of the last day uses the 23:59 values
    if tt.min() < t[0] or tt.max() >= t[-1] + 60:
        raise ValueError("Requested times fall outside the downloaded Qin-Denton data.")

    od = {name: np.interp(tt, t, data[:, col]) for name, col in QD_COLUMNS.items()}
    # IRBEM uses Kp x 10 (same scale as the OMNI2 path above); T01/TS05 ignore it
    # (TS05 needs Pdyn, Dst, ByIMF, BzIMF and W1-W6).
    od["Kp"] = od["Kp"] * 10.0
    for name, v in od.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Qin-Denton '{name}' has non-finite values near the requested time.")
    od["UTC"] = np.array(utc, dtype=object)
    od["ticks"] = ticks
    return _as_omnivals(od)


def get_omnivals(cfg, ticks, ext_model=None):
    """
    Driver values (Kp, Dst, solar wind, IMF, G/W parameters...) interpolated to
    `ticks`, in the dict-like format that IRBEM (`omnivals=`) expects.

    ext_model : IRBEM external field name.  Default cfg.EXTERNAL_MODEL.
                '0'                 -> dummy table, no database needed
                T01/T01STORM/T05    -> ISWA Qin-Denton 1-min files
                T89/T96/...         -> SpacePy OMNI2 (or Qin-Denton) database
    """
    model = str(cfg.EXTERNAL_MODEL if ext_model is None else ext_model).upper()
    if model == IRBEM_NO_EXTERNAL:
        return null_omnivals(len(ticks))
    if model in QD_ONLY_MODELS:
        return qd_omnivals(cfg, ticks)

    import spacepy.omni as omni
    dbase = ensure_omni_data(cfg, needs_qd=False)
    od = omni.get_omni(ticks, dbase=dbase)
    return standardize_omni(od) if dbase == "OMNI2hourly" else od


def load_drivers(cfg):
    """
    Read Kp (and Dst) for the 24 h before cfg.DATE from the hourly OMNI /
    Qin-Denton database.  Used by Layer D (plasmapause).

    Returns a dict with: Kp_max12, Kp_max24 (max Kp in the previous 12/24 h),
    Dst_now.  Layers B and C do NOT call this: they pass `omnivals` straight
    to IRBEM (see get_omnivals).
    """
    import spacepy.omni as omni
    import spacepy.time as spt

    # Create a list of times from 24 hours before to the reference time
    times = [cfg.DATE - timedelta(hours=h) for h in range(24, -1, -1)]

    # Kp/Dst only -> OMNI2 is enough, whatever the external field model is
    dbase = ensure_omni_data(cfg, needs_qd=False)
    od = omni.get_omni(spt.Ticktock(times, "UTC"), dbase=dbase)
    if dbase == "OMNI2hourly":
        od = standardize_omni(od)

    # Extract Kp and Dst values, converting Kp to a float array
    kp = np.asarray(od["Kp"], dtype=float)
    if np.nanmax(kp) > 9.5:          # some databases store Kp x 10
        kp = kp / 10.0
    return dict(
        Kp_max12=float(np.nanmax(kp[-13:])),
        Kp_max24=float(np.nanmax(kp)),
        Dst_now=float(np.asarray(od["Dst"], dtype=float)[-1]),
    )


# =============================================================================
# SECTION 3 - UTILITIES
# =============================================================================
# Normalize the longitudes to the -180 to 180 range
def wrap_lon(lon):
    """Wrap longitudes to [-180, 180)."""
    return (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0

# Draw a line of longitude-latitude coordinates on a cartographic map
def plot_wrapped_line(ax, lon, lat, label=None, **kw):
    """
    Plot a lon/lat line on a PlateCarree map.  Where the line crosses the +-180
    deg meridian, the crossing point is interpolated, so the line reaches the
    edge of the map and continues on the other side (no gap).  The line is also
    split at NaNs.  Only the first piece receives `label`.
    """
    lon = wrap_lon(lon)
    lat = np.asarray(lat, dtype=float)
    pieces, cl, ca = [], [], []
    for k in range(len(lon)):
        if not (np.isfinite(lon[k]) and np.isfinite(lat[k])):
            if cl:
                pieces.append((cl, ca))
            cl, ca = [], []
            continue
        if cl and abs(lon[k] - cl[-1]) > 180:           # crosses the dateline
            x0, y0 = cl[-1], ca[-1]
            edge = 180.0 if x0 > 0 else -180.0
            x1s = lon[k] + 360.0 if x0 > 0 else lon[k] - 360.0
            f = (edge - x0) / (x1s - x0)
            yc = y0 + f * (lat[k] - y0)
            cl.append(edge)
            ca.append(yc)
            pieces.append((cl, ca))
            cl, ca = [-edge], [yc]
        cl.append(lon[k])
        ca.append(lat[k])
    if cl:
        pieces.append((cl, ca))
    first = True
    for lo, la in pieces:
        ax.plot(lo, la, transform=ccrs.PlateCarree(),
                label=label if first else None, **kw)
        first = False


def disk_cache(cfg, key, compute):
    """
    Cache an expensive result on disk.  `key` is any JSON-able dict that fully
    describes the calculation (date, model, grid...).  If the same key was
    computed before, the pickled result is returned instead of recomputing.
    """
    Path(cfg.CACHE_DIR).mkdir(parents=True, exist_ok=True)
    name = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    f = Path(cfg.CACHE_DIR) / f"{name}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    result = compute()
    tmp = f.with_suffix(f".{os.getpid()}.part")     # an interrupted run never leaves half a file
    with open(tmp, "wb") as fh:
        pickle.dump(result, fh)
    os.replace(tmp, f)
    return result


def _irbem():
    """Import SpacePy/IRBEM lazily, with a clear message if missing."""
    try:
        import spacepy.irbempy as irb
        import spacepy.coordinates as spc
        import spacepy.time as spt
    except ImportError as err:
        raise ImportError("This layer needs SpacePy with IRBEM: pip install spacepy") from err
    return irb, spc, spt


def trace_to_ionosphere(cfg, when, xyz_Re, coord_sys, hemi, ext_model=None):
    """
    Trace magnetic field lines from points in space down to the map altitude.

    when      : list of datetimes (one per point)
    xyz_Re    : (N,3) cartesian positions in Re, in coordinate system `coord_sys`
                ('SM', 'GSM', 'GSE', 'GEO', ...)
    hemi      : 'north' or 'south'
    ext_model : IRBEM external field used for the tracing.  Default
                cfg.EXTERNAL_MODEL.  '0' = internal field (IGRF) only.
    Returns (lat, lon) in geodetic degrees, NaN where the tracing failed
    (e.g. open field lines).
    """
    irb, spc, spt = _irbem()
    model = cfg.EXTERNAL_MODEL if ext_model is None else ext_model
    ticks = spt.Ticktock(list(when), "UTC")
    loci = spc.Coords(np.asarray(xyz_Re, dtype=float), coord_sys, "car",
                      units=["Re", "Re", "Re"], ticks=ticks)

    # Give IRBEM the drivers explicitly, so it never opens a missing database.
    # (Only if this SpacePy version's find_footpoint accepts `omnivals`.)
    kw = {}
    if "omnivals" in inspect.signature(irb.find_footpoint).parameters:
        kw["omnivals"] = get_omnivals(cfg, ticks, model)
    else:
        warnings.warn("irbempy.find_footpoint has no 'omnivals' argument in this "
                      "SpacePy version; IRBEM will use its default driver database.")

    res = irb.find_footpoint(ticks, loci, extMag=model,
                             hemi=hemi, alt=cfg.MAP_ALT_KM, **kw)
    fp = res["loci"]
    if fp.dtype != "GDZ":
        fp = fp.convert("GDZ", "sph")
    data = np.asarray(fp.data, dtype=float)       # GDZ columns: [alt_km, lat, lon]
    lat, lon = data[:, 1].copy(), data[:, 2].copy()
    bad = (np.abs(lat) > 90) | ~np.isfinite(lat) | ~np.isfinite(lon)
    lat[bad], lon[bad] = np.nan, np.nan
    return lat, wrap_lon(lon)


def trace_robust(cfg, when, xyz_Re, coord_sys, hemi, ext_model=None, name="",
                 fallback_igrf=False):
    """
    Like trace_to_ionosphere, but one bad point never ruins the whole track:
      1. all points are traced in one call;
      2. any point that came back NaN (or if the whole call raised an error) is
         traced again ALONE, inside try/except;
      3. if `fallback_igrf` is True and the model is not already IGRF-only, the
         points that are STILL NaN are traced with the internal field only
         (IRBEM extMag = '0'), again in one call and then point by point.
    Returns (lat, lon, used_fallback): lat/lon have NaN only where the tracing
    really failed; used_fallback is a boolean array, True for the points that
    were obtained with the IGRF fallback (step 3).
    """
    n = len(when)
    lat = np.full(n, np.nan)
    lon = np.full(n, np.nan)
    xyz_Re = np.asarray(xyz_Re, dtype=float)
    model = cfg.EXTERNAL_MODEL if ext_model is None else ext_model

    def _fill(model_):
        todo = np.where(~np.isfinite(lat))[0]
        if len(todo) == 0:
            return
        try:
            la, lo = trace_to_ionosphere(cfg, [when[k] for k in todo], xyz_Re[todo],
                                         coord_sys, hemi, model_)
            lat[todo], lon[todo] = la, lo
        except Exception as err:
            warnings.warn(f"{name} ({hemi}): tracing of {len(todo)} point(s) with "
                          f"extMag={model_} failed as a block ({type(err).__name__}: {err}); "
                          "retrying point by point.")
        for k in np.where(~np.isfinite(lat))[0]:
            try:
                la, lo = trace_to_ionosphere(cfg, [when[k]], xyz_Re[k:k + 1],
                                             coord_sys, hemi, model_)
                lat[k], lon[k] = la[0], lo[0]
            except Exception:
                pass

    _fill(model)
    used_fallback = np.zeros(n, dtype=bool)
    if fallback_igrf and str(model).upper() != IRBEM_NO_EXTERNAL:
        before = np.isfinite(lat).copy()
        _fill(IRBEM_NO_EXTERNAL)
        used_fallback = np.isfinite(lat) & ~before
    return lat, lon, used_fallback


def equatorial_ring(radius_Re, mlt_hours):
    """
    Equatorial points (SM cartesian, z = 0) at given radius and MLT.
    In SM, +x points to the Sun, so MLT = 12 h is on +x.
    """
    phi = np.deg2rad((np.asarray(mlt_hours, dtype=float) - 12.0) * 15.0)
    r = np.broadcast_to(radius_Re, phi.shape)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), np.zeros_like(phi)])

#%%

# =============================================================================
# SECTION 4 - BASE MAP  (canvas only, no physics)
# =============================================================================
def make_base_map(cfg):
    proj = {"PlateCarree": ccrs.PlateCarree(), "Robinson": ccrs.Robinson()}[cfg.PROJECTION]
    fig = plt.figure(figsize=(13, 6.5))
    ax = plt.axes(projection=proj)
    ax.set_global()
    if cfg.DRAW_COASTLINES:
        try:
            ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="k", zorder=5)
        except Exception as err:   # e.g. no internet for Natural Earth download
            warnings.warn(f"Coastlines not drawn: {err}")
    gl = ax.gridlines(draw_labels=(cfg.PROJECTION == "PlateCarree"), linewidth=0.3,
                      color="gray", alpha=0.6, linestyle=":",
                      xlocs=np.arange(-180, 181, 60), ylocs=np.arange(-90, 91, 30))
    if hasattr(gl, "top_labels"):
        gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {"size": cfg.FONT_SIZE}
    gl.ylabel_style = {"size": cfg.FONT_SIZE}
    return fig, ax


#%%

# =============================================================================
# SECTION 5 - LAYER A: TOTAL MAGNETIC FIELD INTENSITY  (IGRF)
# =============================================================================
def plot_B_intensity(ax, cfg):
    """
    Filled contour of total intensity F = sqrt(Be^2 + Bn^2 + Bu^2) [nT] from IGRF
    at altitude cfg.MAP_ALT_KM on cfg.DATE.  Needs no external field/drivers.
    """
    import ppigrf
    lons = np.arange(-180, 180 + 1e-6, cfg.GRID_STEP_DEG)
    lats = np.arange(-90, 90 + 1e-6, cfg.GRID_STEP_DEG)
    # ppigrf divides by sin(colatitude): exactly +-90 deg gives NaN / a RuntimeWarning
    lats = np.clip(lats, -89.99, 89.99)
    lon2d, lat2d = np.meshgrid(lons, lats)
    # ppigrf takes geodetic lat/lon (deg), height above ellipsoid (km), a datetime
    Be, Bn, Bu = ppigrf.igrf(lon2d, lat2d, cfg.MAP_ALT_KM, cfg.DATE)
    F = np.sqrt(Be ** 2 + Bn ** 2 + Bu ** 2).squeeze()
    i, j = np.unravel_index(np.argmin(F), F.shape)
    print(f"  F minimum (SAA) at {cfg.MAP_ALT_KM:g} km: {F[i, j]:.0f} nT at "
          f"lat {lats[i]:.0f}, lon {lons[j]:.0f} (grid step {cfg.GRID_STEP_DEG:g} deg)")
    cs = ax.contourf(lon2d, lat2d, F, levels=cfg.B_LEVELS, cmap=cfg.CMAP,
                     transform=ccrs.PlateCarree(), zorder=1)
    cb = plt.colorbar(cs, ax=ax, orientation="horizontal", pad=0.08, shrink=0.7)
    cb.set_label(f"Total field intensity F (nT), IGRF, alt = {cfg.MAP_ALT_KM:g} km",
                 fontsize=cfg.FONT_SIZE)
    cb.ax.tick_params(labelsize=cfg.FONT_SIZE)

# =============================================================================
# SECTION 5b - LAYER M: McILWAIN L CONTOURS  (IGRF only)
# =============================================================================
def compute_lm_grid(cfg):
    """McIlwain L (IGRF, local pitch angle 90 deg) on a lat/lon grid at MAP_ALT_KM."""
    irb, spc, spt = _irbem()
    lons = np.arange(-180, 180 + 1e-6, cfg.LM_STEP_DEG)
    # L > 10 beyond ~80 deg of latitude: not needed, and the poles are singular
    lats = np.arange(-80, 80 + 1e-6, cfg.LM_STEP_DEG)
    lon2d, lat2d = np.meshgrid(lons, lats)

    def _compute():
        n = lon2d.size
        ticks = spt.Ticktock([cfg.DATE] * n, "UTC")
        loci = spc.Coords(np.column_stack([np.full(n, cfg.MAP_ALT_KM), lat2d.ravel(),
                                           lon2d.ravel()]),
                          "GDZ", "sph", units=["km", "deg", "deg"], ticks=ticks)
        out = irb.get_Lm(ticks, loci, [90], extMag=IRBEM_NO_EXTERNAL, intMag="IGRF",
                         omnivals=null_omnivals(n))
        # negative sign = loss cone (see the docstring at the top); |Lm| is L
        Lm = np.abs(np.asarray(out["Lm"], dtype=float)).reshape(lon2d.shape)
        Lm[~(Lm < 50)] = np.nan
        return Lm

    key = dict(kind="lm_grid", date=cfg.DATE.isoformat(), field=IRBEM_NO_EXTERNAL,
               step=cfg.LM_STEP_DEG, alt=cfg.MAP_ALT_KM)
    return lon2d, lat2d, disk_cache(cfg, key, _compute)


def plot_Lm(ax, cfg):
    """Contour lines of the McIlwain L, labelled on the line."""
    lon2d, lat2d, Lm = compute_lm_grid(cfg)
    cs = ax.contour(lon2d, lat2d, np.ma.masked_invalid(Lm), levels=sorted(cfg.LM_LEVELS),
                    colors="white", linewidths=1.6, transform=ccrs.PlateCarree(), zorder=6)
    halo = [pe.withStroke(linewidth=3, foreground="0.15")]
    cs.set_path_effects(halo)
    for txt in ax.clabel(cs, fmt="%g", fontsize=cfg.FONT_SIZE, inline=True):
        txt.set_path_effects(halo)


# =============================================================================
# SECTION 6 - LAYER B: L* CONTOURS  (IGRF only or IGRF + external field)
# =============================================================================
def lstar_radii(cfg):
    """Equatorial radii [Re] of the L* grid (LSTAR_R_LIST, or LSTAR_R_GRID)."""
    if len(cfg.LSTAR_R_LIST):
        R = np.array(sorted({float(r) for r in cfg.LSTAR_R_LIST}))
    else:
        r0, r1, dr = cfg.LSTAR_R_GRID
        R = np.arange(r0, r1 + 1e-9, dr)
    if np.any(R <= 1.0):
        warnings.warn("Radii <= 1 Re are inside the Earth: dropped from the L* grid.")
        R = R[R > 1.0]
    return R


def compute_lstar_grid(cfg):
    """
    L* on a COARSE equatorial grid (radius x MLT, SM, z = 0) + footpoints in both
    hemispheres.  Computed ONE RADIUS AT A TIME: progress is printed and each
    finished row is cached on disk (an interrupted run resumes, and rows are
    reused when you add new radii).  Field chosen by cfg.LSTAR_FIELD:
        "IGRF"     -> internal field only (extMag = '0')
        "EXTERNAL" -> IGRF + cfg.EXTERNAL_MODEL (e.g. TS05 = 'T05')
    The same field is used for the footpoint tracing.  alpha = 90 deg.
    """
    ext = lstar_ext_model(cfg)
    irb, spc, spt = _irbem()
    R = lstar_radii(cfg)
    MLT = np.arange(0.0, 24.0, cfg.LSTAR_MLT_STEP)
    Ls = np.full((len(R), len(MLT)), np.nan)
    fp = {h: (np.full(Ls.shape, np.nan), np.full(Ls.shape, np.nan))
          for h in ("north", "south")}

    def _row(r):
        xyz = equatorial_ring(np.full(len(MLT), r), MLT)
        when = [cfg.DATE] * len(xyz)
        ticks = spt.Ticktock(when, "UTC")
        loci = spc.Coords(xyz, "SM", "car", units=["Re", "Re", "Re"], ticks=ticks)
        omnivals = get_omnivals(cfg, ticks, ext)
        out = irb.get_Lstar(ticks, loci, alpha=[90], extMag=ext, omnivals=omnivals)
        L = np.asarray(out["Lstar"], dtype=float)[:, 0]
        L[(L <= 0) | (L > 50) | ~np.isfinite(L)] = np.nan     # IRBEM fill = -1e31
        f = {h: trace_to_ionosphere(cfg, when, xyz, "SM", h, ext_model=ext)
             for h in ("north", "south")}
        return dict(L=L, fp=f)

    t_start = time.time()
    for i, r in enumerate(R):
        # The date matters even for IGRF only (the IGRF coefficients change with time).
        key = dict(kind="lstar_row", date=cfg.DATE.isoformat(), field=str(ext),
                   R=float(r), mlt=cfg.LSTAR_MLT_STEP, alt=cfg.MAP_ALT_KM)
        res = disk_cache(cfg, key, lambda r=r: _row(r))
        Ls[i] = res["L"]
        for h in ("north", "south"):
            fp[h][0][i], fp[h][1][i] = res["fp"][h]
        print(f"  L* row {i + 1}/{len(R)} (R = {r:.2f} Re) done, "
              f"{time.time() - t_start:.0f} s elapsed", flush=True)
    return dict(R=R, MLT=MLT, Lstar=Ls, fp=fp)


def _level_ring(Lstar, lat, lon, level):
    """
    For each MLT column: find where L*(R) crosses `level` and interpolate the
    footpoint lat/lon there.  Returns lat, lon of the contour ring (NaN where
    the level is not reached, e.g. outside the closed field-line region).
    """
    nM = Lstar.shape[1]
    out_lat, out_lon = np.full(nM, np.nan), np.full(nM, np.nan)
    for j in range(nM):
        ok = np.isfinite(Lstar[:, j]) & np.isfinite(lat[:, j]) & np.isfinite(lon[:, j])
        if ok.sum() < 2:
            continue
        L = Lstar[ok, j]
        order = np.argsort(L)
        L = L[order]
        if not (L[0] <= level <= L[-1]):
            continue
        la = lat[ok, j][order]
        lo = np.rad2deg(np.unwrap(np.deg2rad(lon[ok, j][order])))
        out_lat[j] = np.interp(level, L, la)
        out_lon[j] = np.interp(level, L, lo)
    return out_lat, wrap_lon(out_lon)


def plot_Lstar(ax, cfg):
    """Draw one line per L* level and per hemisphere over the map."""
    g = compute_lstar_grid(cfg)
    cmap = plt.get_cmap("autumn_r")
    tag = lstar_field_label(cfg)
    for i, level in enumerate(cfg.LSTAR_LEVELS):
        color = cmap(i / max(1, len(cfg.LSTAR_LEVELS) - 1))
        for hemi in ("north", "south"):
            lat, lon = g["fp"][hemi]
            rl, ro = _level_ring(g["Lstar"], lat, lon, level)
            n_miss = int(np.sum(~np.isfinite(rl)))
            if n_miss:
                warnings.warn(f"L* = {level} ({hemi}): no contour point in {n_miss} of "
                              f"{len(rl)} MLT columns (level outside the L* range of the "
                              "grid, or failed footpoints). Add radii to LSTAR_R_LIST "
                              "or run --diagnose.")
            rl, ro = np.append(rl, rl[0]), np.append(ro, ro[0])   # close the MLT ring
            if np.isfinite(rl).sum() < 2:
                continue
            plot_wrapped_line(ax, ro, rl, color=color, lw=0.7, zorder=3,
                              label=f"L* = {level}" if hemi == "north" else None)
            k = np.where(np.isfinite(rl))[0][0]                    # label on the line
            ax.text(ro[k], rl[k], f"{level}", transform=ccrs.PlateCarree(),
                    fontsize=cfg.FONT_SIZE, color=color, zorder=6,
                    bbox=dict(fc="white", ec="none", alpha=0.6, pad=0.5))


def diagnose_lstar(cfg):
    """
    Print where the L* layer has holes (use it to investigate gaps in the lines):
      1. NaN in the L* grid, per equatorial radius;
      2. NaN in the traced footpoints (lat/lon), per hemisphere and radius;
      3. for every L* level / hemisphere: MLT columns where the contour ring has
         no point (with the L* range available in that column), and the largest
         latitude / longitude step between neighbouring points.
    """
    g = compute_lstar_grid(cfg)
    R, MLT, Ls = g["R"], g["MLT"], g["Lstar"]
    print(f"\n=== L* diagnostics | {cfg.DATE:%Y-%m-%d %H:%M} UTC | field: {lstar_field_label(cfg)} ===")
    print(f"L* grid: {np.isnan(Ls).sum()} NaN of {Ls.size}")
    for i, r in enumerate(R):
        n = int(np.isnan(Ls[i]).sum())
        if n:
            print(f"  R = {r:5.2f} Re -> {n} MLTs without L*")

    for hemi in ("north", "south"):
        lat, lon = g["fp"][hemi]
        bad = ~(np.isfinite(lat) & np.isfinite(lon))
        print(f"Footpoints ({hemi}): {int(bad.sum())} NaN of {bad.size}")
        for i, r in enumerate(R):
            if bad[i].any():
                print(f"  R = {r:5.2f} Re -> MLT {[float(m) for m in MLT[bad[i]]]}")

    finite = np.isfinite(Ls)
    lo_col = np.where(finite, Ls, np.inf).min(axis=0)     # min L* of each MLT column
    hi_col = np.where(finite, Ls, -np.inf).max(axis=0)
    for level in cfg.LSTAR_LEVELS:
        for hemi in ("north", "south"):
            lat, lon = g["fp"][hemi]
            rl, ro = _level_ring(Ls, lat, lon, level)
            ok = np.isfinite(rl)
            miss = [float(m) for m in MLT[~ok]]
            msg = f"L* = {level} ({hemi}): ring missing at MLT {miss if miss else 'none'}"
            if ok.sum() >= 2:
                dlat = np.abs(np.diff(rl[ok])).max()
                dlon = np.rad2deg(np.abs(np.diff(np.unwrap(np.deg2rad(ro[ok]))))).max()
                msg += f" | max step: dlat = {dlat:.1f} deg, dlon = {dlon:.1f} deg"
            print(msg)
            for j in np.where(~ok)[0]:
                rng = (f"L* in [{lo_col[j]:.2f}, {hi_col[j]:.2f}]"
                       if np.isfinite(lo_col[j]) else "no valid L*")
                print(f"      MLT {MLT[j]:g}: {rng}")
    print()


# =============================================================================
# SECTION 7 - LAYER C: PROBE FOOTPRINTS
# =============================================================================
def _gmst_rad(jd):
    """Greenwich mean sidereal time [rad] from a Julian date (UT1 ~ UTC)."""
    d = jd - 2451545.0
    T = d / 36525.0
    g = 280.46061837 + 360.98564736629 * d + 0.000387933 * T ** 2 - T ** 3 / 38710000.0
    return np.deg2rad(g % 360.0)


def _tle_text_has_pairs(text):
    """True if `text` contains at least one TLE pair (line '1 ' followed by '2 ')."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return any(lines[i].startswith("1 ") and lines[i + 1].startswith("2 ")
               for i in range(len(lines) - 1))


def _download_tle_spacetrack(cfg, dest):
    """
    Historical TLEs of cfg.PROBAV_NORAD in [DATE - TLE_WINDOW_DAYS, DATE + TLE_WINDOW_DAYS]
    from Space-Track (class gp_history).  Uses the SPACETRACK_USER /
    SPACETRACK_PASSWORD environment variables.  Returns True if `dest` was written.

    Two steps, as Space-Track recommends: (1) log in and keep the session cookie,
    (2) GET the query URL.  (The old version sent the query URL inside the login
    form: urlencode() then turned the '%20' of 'orderby/EPOCH%20asc' into '%2520',
    which Space-Track rejects with HTTP 400.)
    """
    user = os.environ.get("SPACETRACK_USER", "")
    pwd = os.environ.get("SPACETRACK_PASSWORD", "")
    if not (user and pwd):
        warnings.warn("SPACETRACK_USER / SPACETRACK_PASSWORD are not set: skipping "
                      "the Space-Track download (see the top of this file).")
        return False
    d0 = cfg.DATE - timedelta(days=cfg.TLE_WINDOW_DAYS)
    d1 = cfg.DATE + timedelta(days=cfg.TLE_WINDOW_DAYS)
    base = ("https://www.space-track.org/basicspacedata/query/class/gp_history/"
            f"NORAD_CAT_ID/{cfg.PROBAV_NORAD}/")
    tail = "/orderby/EPOCH%20asc/format/tle"
    # Two equivalent ways to write the EPOCH range; the second is tried only if
    # the first gives no TLE.
    queries = [
        f"{base}EPOCH/%3E{d0:%Y-%m-%d},%3C{d1:%Y-%m-%d}{tail}",
        f"{base}EPOCH/{d0:%Y-%m-%d}--{d1:%Y-%m-%d}{tail}",
    ]

    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    print(f"Downloading PROBA-V TLEs from Space-Track ({d0:%Y-%m-%d} to {d1:%Y-%m-%d})")
    login_body = urllib.parse.urlencode({"identity": user, "password": pwd}).encode()
    with opener.open("https://www.space-track.org/ajaxauth/login", data=login_body,
                     timeout=cfg.TLE_TIMEOUT_S) as resp:
        login_answer = resp.read().decode("utf-8", errors="replace")
    if "fail" in login_answer.lower():
        warnings.warn("Space-Track login failed (wrong user/password?). Answer: "
                      + login_answer[:120].strip())
        return False

    last = ""
    for q in queries:
        try:
            with opener.open(q, timeout=cfg.TLE_TIMEOUT_S) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except Exception as err:
            last = f"{type(err).__name__}: {err}"
            continue
        if _tle_text_has_pairs(text):
            dest.write_text(text)
            return True
        last = text[:120].strip()
    warnings.warn("Space-Track returned no TLE for that period (no TLE in the window, "
                  "or the query was rejected).  Last answer: " + last)
    return False


def _download_tle_celestrak(cfg, dest):
    """CURRENT TLE of cfg.PROBAV_NORAD from Celestrak (no account needed)."""
    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={cfg.PROBAV_NORAD}&FORMAT=TLE"
    print(f"Downloading current PROBA-V TLE from {url}")
    with urllib.request.urlopen(url, timeout=cfg.TLE_TIMEOUT_S) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    if not _tle_text_has_pairs(text):
        raise RuntimeError("Celestrak returned no TLE: " + text[:120].strip())
    dest.write_text(text)


def ensure_tle_file(cfg):
    """
    Return the path of a usable PROBA-V TLE file:
      1. cfg.PROBAV_TLE_FILE if it exists;
      2. otherwise (if cfg.AUTO_DOWNLOAD_TLE) a Space-Track download into that name
         (historical TLEs near cfg.DATE; uses SPACETRACK_USER / SPACETRACK_PASSWORD);
      3. otherwise the CURRENT Celestrak TLE, saved as <name>_current<ext> (only
         useful for dates close to today: ephemeris_tle() refuses a TLE farther
         than cfg.TLE_MAX_GAP_DAYS from the requested date).
    If nothing works, the (missing) main path is returned and ephemeris_tle()
    raises a clear FileNotFoundError.
    """
    main = Path(cfg.PROBAV_TLE_FILE)
    if main.exists() and main.stat().st_size > 0:
        return main
    if not cfg.AUTO_DOWNLOAD_TLE:
        return main
    try:
        if _download_tle_spacetrack(cfg, main):
            return main
    except Exception as err:
        warnings.warn(f"Space-Track download failed ({type(err).__name__}: {err}).")
    fallback = main.with_name(main.stem + "_current" + main.suffix)
    if not (fallback.exists() and fallback.stat().st_size > 0):
        try:
            _download_tle_celestrak(cfg, fallback)
        except Exception as err:
            warnings.warn(f"Celestrak download failed ({type(err).__name__}: {err}).")
            return main
    warnings.warn(f"Using the CURRENT Celestrak TLE ('{fallback}').  For {cfg.DATE:%Y-%m-%d} "
                  "this is inaccurate or fails: check the Space-Track credentials "
                  f"(environment variables) or put historical TLEs in '{main}' for a "
                  "correct PROBA-V position.")
    return fallback


def ephemeris_tle(tle_file, times, max_gap_days=30.0):
    """
    7a (LEO, PROBA-V): positions from the TLE closest in time to `times`,
    propagated with SGP4.  Returns (xyz_GEO_Re, 'GEO').
    TLE file: plain text, many TLEs allowed (lines starting '1 ' and '2 ').
    Historical TLEs: https://www.space-track.org (free account), NORAD 39159.
    If the closest TLE is more than `max_gap_days` from the requested time, a
    RuntimeError is raised (the position would be wrong by thousands of km).
    """
    from sgp4.api import Satrec, jday
    if not Path(tle_file).exists():
        raise FileNotFoundError(f"TLE file '{tle_file}' not found")
    lines = [ln.strip() for ln in open(tle_file) if ln.strip()]
    tles = [(lines[i], lines[i + 1]) for i in range(len(lines) - 1)
            if lines[i].startswith("1 ") and lines[i + 1].startswith("2 ")]
    if not tles:
        raise ValueError(f"No TLE pairs found in '{tle_file}'")
    tmid = times[len(times) // 2]
    jd_mid = sum(jday(tmid.year, tmid.month, tmid.day, tmid.hour, tmid.minute, 0.0))
    sats = [Satrec.twoline2rv(a, b) for a, b in tles]
    sat = min(sats, key=lambda s: abs(s.jdsatepoch + s.jdsatepochF - jd_mid))
    gap_days = abs(sat.jdsatepoch + sat.jdsatepochF - jd_mid)
    if gap_days > max_gap_days:
        raise RuntimeError(
            f"The TLE closest to {tmid:%Y-%m-%d} is {gap_days:.0f} days away from it "
            f"(limit {max_gap_days:g}): the PROBA-V position would be wrong, so it is "
            f"skipped.  Get TLEs near that date from Space-Track and save them in "
            f"'{tle_file}' (delete the file if it holds TLEs from another date).")
    out = np.full((len(times), 3), np.nan)
    for k, t in enumerate(times):
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second)
        err, r, _v = sat.sgp4(jd, fr)
        if err != 0:
            continue
        th = _gmst_rad(jd + fr)                       # TEME -> Earth-fixed (GEO)
        c, s = np.cos(th), np.sin(th)
        out[k] = [c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2]]
    if not np.isfinite(out).any():
        raise RuntimeError(f"SGP4 failed for all times (TLE {gap_days:.0f} days from the "
                           "requested date); use TLEs close to the requested date.")
    return out / RE_KM, "GEO"


def ephemeris_ssc(sat_id, times):
    """
    7a (THEMIS, Van Allen Probes): positions from NASA SSCWeb (sscws package).
    SSCWeb returns GSE by default; positions are interpolated onto `times`.
    Times outside the range returned by SSCWeb give NaN (they are NOT filled with
    the first/last position, which would collapse the track into a single point).
    Returns (xyz_Re, 'GSE').
    """
    from sscws.sscws import SscWs
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    pad = timedelta(minutes=10)
    res = SscWs().get_locations([sat_id], [iso(times[0] - pad), iso(times[-1] + pad)])
    if res.get("HttpStatus", 200) != 200 or not res.get("Data"):
        raise RuntimeError(f"SSCWeb returned no data for '{sat_id}' (status {res.get('HttpStatus')})")
    d = res["Data"][0]
    to_ts = lambda t: (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()
    t_src = np.array([to_ts(t) for t in d["Time"]])
    t_new = np.array([to_ts(t.replace(tzinfo=timezone.utc)) if t.tzinfo is None else to_ts(t)
                      for t in times])
    c = d["Coordinates"][0]
    cols = []
    for k in "XYZ":
        v = np.asarray(c[k], dtype=float)
        good = np.isfinite(v) & np.isfinite(t_src)
        if good.sum() < 2:
            raise RuntimeError(f"SSCWeb gave fewer than 2 valid positions for '{sat_id}'.")
        cols.append(np.interp(t_new, t_src[good], v[good], left=np.nan, right=np.nan))
    xyz = np.column_stack(cols)
    n_ok = int(np.isfinite(xyz).all(axis=1).sum())
    if n_ok < len(times):
        warnings.warn(f"{sat_id}: SSCWeb positions cover only {n_ok} of {len(times)} track times.")
    return xyz / RE_KM, "GSE"


def _subsatellite_latlon(xyz_geo_Re):
    """Geodetic lat/lon of the point below a satellite given in GEO cartesian."""
    x, y, z = xyz_geo_Re.T
    lon = np.rad2deg(np.arctan2(y, x))
    lat_gc = np.arctan2(z, np.hypot(x, y))
    f = 1 / 298.257223563
    lat = np.rad2deg(np.arctan(np.tan(lat_gc) / (1 - f) ** 2))
    return lat, lon


def _draw_probe_track(ax, cfg, name, sty, hemi, lat, lon, i0, fb=None):
    """
    Draw ONE footprint track of ONE probe:
      * the line (solid = north / sub-satellite, dashed = south),
      * a small dot at every sample of the track (optional),
      * an OPEN circle on the samples obtained with the IGRF fallback (`fb`),
      * the big symbol at the exact instant DATE (index i0).
    The line is drawn even if some samples are NaN (it is split at the gaps).
    """
    ls = "--" if hemi == "south" else "-"
    plot_wrapped_line(ax, lon, lat, color=sty["color"], ls=ls, lw=cfg.TRACK_LW,
                      zorder=7, label=name if hemi in ("north", "sub-satellite") else None)
    good = np.isfinite(lat) & np.isfinite(lon)
    fb = np.zeros(len(lat), dtype=bool) if fb is None else np.asarray(fb, dtype=bool)
    if cfg.TRACK_DOTS:
        dots = good & ~fb
        if dots.any():
            ax.plot(wrap_lon(lon[dots]), lat[dots], linestyle="none", marker=".",
                    color=sty["color"], ms=4, zorder=7, transform=ccrs.PlateCarree())
    if (good & fb).any():
        ax.plot(wrap_lon(lon[good & fb]), lat[good & fb], linestyle="none", marker="o",
                mfc="none", mec=sty["color"], mew=1.0, ms=5, zorder=7,
                transform=ccrs.PlateCarree())
    if np.isfinite(lat[i0]) and np.isfinite(lon[i0]):
        ax.plot(wrap_lon(lon[i0]), lat[i0], marker=sty["marker"], color=sty["color"],
                mec="k", mew=1.0, ms=cfg.MARKER_SIZE + (3 if sty["marker"] == "*" else 0),
                linestyle="none", zorder=9, transform=ccrs.PlateCarree())


def plot_footprints(ax, cfg):
    """
    7a get positions -> 7b trace to map altitude -> 7c plot track + marker at DATE.
    A probe that fails (no data, no TLE, outside mission) is skipped with a
    warning; the other probes are still drawn.
    Line style: solid = north footprint (or sub-satellite point), dashed = south.
    Every probe (Van Allen Probes, THEMIS, PROBA-V) gets BOTH the line with the
    track DATE-TRACK_BEFORE_MIN ... DATE+TRACK_AFTER_MIN and the symbol at DATE.
    Returns True if any point was obtained with the IGRF fallback (so that the
    legend can explain the open circles).
    """
    n_b, n_a, step = cfg.TRACK_BEFORE_MIN, cfg.TRACK_AFTER_MIN, cfg.TRACK_STEP_MIN
    offsets = np.arange(-(n_b // step), n_a // step + 1)           # offset 0 == DATE
    times = [cfg.DATE + timedelta(minutes=int(k * step)) for k in offsets]
    i0 = int(np.where(offsets == 0)[0][0])
    any_fallback = False

    for name in cfg.PROBES:
        sty = PROBE_STYLE[name]
        t0, t1 = MISSION_WINDOWS[name]
        if not (t0 <= cfg.DATE <= t1):
            warnings.warn(f"{name}: {cfg.DATE:%Y-%m-%d} is outside its mission window "
                          f"({t0:%Y-%m-%d} to {t1:%Y-%m-%d}); skipped.")
            continue
        try:
            if sty["source"] == "tle":
                tle_path = ensure_tle_file(cfg)
                xyz, system = ephemeris_tle(tle_path, times, cfg.TLE_MAX_GAP_DAYS)
            else:
                xyz, system = ephemeris_ssc(sty["sat"], times)

            tracks = {}     # hemi -> (lat, lon, used_fallback)
            if sty["source"] == "tle" and cfg.LEO_AS_SUBSATELLITE:
                lat, lon = _subsatellite_latlon(xyz)
                tracks["sub-satellite"] = (lat, lon, np.zeros(len(times), dtype=bool))
            else:
                ok = np.isfinite(xyz).all(axis=1)
                r_all = np.linalg.norm(xyz, axis=1)                 # distance [Re]
                for hemi in cfg.FOOTPRINT_HEMISPHERES:
                    lat = np.full(len(times), np.nan)
                    lon = np.full(len(times), np.nan)
                    fb = np.zeros(len(times), dtype=bool)
                    if ok.any():
                        w_ok = [t for t, g in zip(times, ok) if g]
                        la, lo, fb_ok = trace_robust(
                            cfg, w_ok, xyz[ok], system, hemi, name=name,
                            fallback_igrf=cfg.FOOTPRINT_FALLBACK_IGRF)
                        lat[ok], lon[ok], fb[ok] = la, lo, fb_ok
                        # Where did the external-field tracing fail?  (distance of
                        # the points that are NaN or needed the IGRF fallback)
                        failed = ok & (fb | ~np.isfinite(lat))
                        if failed.any():
                            print(f"      {name} {hemi}: {cfg.EXTERNAL_MODEL} tracing failed at "
                                  f"{int(failed.sum())} point(s), R = "
                                  f"{r_all[failed].min():.1f}-{r_all[failed].max():.1f} Re "
                                  f"(track R = {r_all[ok].min():.1f}-{r_all[ok].max():.1f} Re)")
                    tracks[hemi] = (lat, lon, fb)

            for hemi, (lat, lon, fb) in tracks.items():
                n_valid = int(np.sum(np.isfinite(lat) & np.isfinite(lon)))
                n_fb = int(fb.sum())
                g = np.isfinite(lat) & np.isfinite(lon)
                dlon = np.rad2deg(np.ptp(np.unwrap(np.deg2rad(lon[g]))))
                print(f"      {name} {hemi}: extensão do traçado = {dlon:.1f}° lon, {np.ptp(lat[g]):.1f}° lat")


                any_fallback = any_fallback or n_fb > 0
                print(f"  {name:9s} {hemi:13s}: {n_valid:2d}/{len(times)} valid track points"
                      + (f" ({n_fb} with IGRF fallback)" if n_fb else "")
                      + ("" if np.isfinite(lat[i0]) else "  (NO valid point at DATE)"))
                if n_valid < 2:
                    warnings.warn(f"{name} ({hemi}): only {n_valid} valid point(s); "
                                  "no line can be drawn.")
                _draw_probe_track(ax, cfg, name, sty, hemi, lat, lon, i0, fb)
        except Exception as err:
            warnings.warn(f"{name}: footprint not drawn ({type(err).__name__}: {err})")
    return any_fallback


# =============================================================================
# SECTION 8 - LAYER D: PLASMAPAUSE
# =============================================================================
def lpp_model(name, mlt, drivers):
    """
    8a. Equatorial plasmapause L-value (Lpp) as a function of MLT and Kp history.
        'CA1992' : Lpp = 5.6  - 0.46  * Kp_max(24 h)   (Carpenter & Anderson 1992)
        'M2002'  : Lpp = 5.39 - 0.382 * Kp_max(12 h)   (Moldwin et al. 2002)
        'OBM2003': O'Brien & Moldwin (2003) MLT-dependent model -> NOT filled in yet.
    CA1992 and M2002 do not depend on MLT, so the plasmapause is a circle in the
    equatorial plane.  An MLT-dependent model only has to change THIS function.
    """
    mlt = np.asarray(mlt, dtype=float)
    if name == "CA1992":
        return np.full(mlt.shape, 5.6 - 0.46 * drivers["Kp_max24"])
    if name == "M2002":
        return np.full(mlt.shape, 5.39 - 0.382 * drivers["Kp_max12"])
    if name == "OBM2003":
        raise NotImplementedError(
            "Fill in the O'Brien & Moldwin (2003) coefficients from the paper "
            "(GRL 30(4), doi:10.1029/2002GL016007) in lpp_model().")
    raise ValueError(f"Unknown plasmapause model '{name}'")


def plot_plasmapause(ax, cfg):
    """8a Lpp(MLT) -> 8b equatorial curve -> 8c trace to ionosphere and draw."""
    drivers = load_drivers(cfg)
    mlt = np.arange(0.0, 24.0 + 1e-9, cfg.PP_MLT_STEP)             # includes 24 = closed ring
    Lpp = lpp_model(cfg.PP_MODEL, mlt, drivers)
    xyz = equatorial_ring(Lpp, mlt)
    when = [cfg.DATE] * len(mlt)
    for hemi in ("north", "south"):
        lat, lon = trace_to_ionosphere(cfg, when, xyz, "SM", hemi)
        plot_wrapped_line(ax, lon, lat, color="cyan", lw=2.2, zorder=4,
                          label=(f"Plasmapause ({cfg.PP_MODEL}, Lpp={Lpp[0]:.1f})"
                                 if hemi == "north" else None))


# =============================================================================
# SECTION 9 - ORCHESTRATOR
# =============================================================================
def build_map(cfg):
    """Create the base map, then call ONLY the enabled layers (bottom -> top)."""
    if not any([cfg.PLOT_B, cfg.PLOT_LM, cfg.PLOT_LSTAR, cfg.PLOT_FOOTPRINTS, cfg.PLOT_PLASMAPAUSE]):
        raise SystemExit("All layers are switched off - nothing to plot.")
    if cfg.PLOT_LSTAR:
        lstar_ext_model(cfg)      # validates LSTAR_FIELD before doing any work
    fig, ax = make_base_map(cfg)
    used_fallback = False
    if cfg.PLOT_B:
        plot_B_intensity(ax, cfg)
    if cfg.PLOT_LM:
        plot_Lm(ax, cfg)
    if cfg.PLOT_LSTAR:
        plot_Lstar(ax, cfg)
    if cfg.PLOT_PLASMAPAUSE:
        plot_plasmapause(ax, cfg)
    if cfg.PLOT_FOOTPRINTS:
        used_fallback = plot_footprints(ax, cfg)

    # Legend OUTSIDE the map, on the right-hand side (savefig uses bbox_inches="tight",
    # so it is not cut off).
    handles, labels = ax.get_legend_handles_labels()
    if cfg.PLOT_FOOTPRINTS and handles:
        # explain the line styles and the symbols of the footprints
        handles += [Line2D([0], [0], color="k", ls="-", lw=1.2),
                    Line2D([0], [0], color="k", ls="--", lw=1.2)]
        b, a = cfg.TRACK_BEFORE_MIN, cfg.TRACK_AFTER_MIN
        win = f"\u00b1{b} min" if a == b else f"-{b}/+{a} min"
        leo = cfg.LEO_AS_SUBSATELLITE and any(str(n).upper().startswith("PROBA") for n in cfg.PROBES)
        labels += [f"north{' / sub-sat.' if leo else ''} ({win})", f"south ({win})"]
        # symbol entries only for the missions actually in cfg.PROBES
        for prefix, mission, marker, ms in (("RBSP", "Van Allen Probes (circle)", "o", 7),
                                            ("THEMIS", "THEMIS (square)", "s", 7),
                                            ("PROBA", "PROBA-V (star)", "*", 10)):
            if any(str(n).upper().startswith(prefix) for n in cfg.PROBES):
                handles.append(Line2D([0], [0], color="gray", marker=marker, mec="k",
                                      ls="none", ms=ms))
                labels.append(f"{mission.split(' (')[0]} at DATE")
        if used_fallback:
            handles.append(Line2D([0], [0], color="gray", marker="o", mfc="none",
                                  ls="none", ms=6))
            labels.append(f"IGRF only ({cfg.EXTERNAL_MODEL} failed)")
    if handles:
        ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  borderaxespad=0.0, fontsize=cfg.FONT_SIZE, ncol=1, framealpha=0.9)

    # Title: say which field each layer uses.
    lstar_igrf = cfg.PLOT_LSTAR and lstar_ext_model(cfg) == IRBEM_NO_EXTERNAL
    lstar_ext = cfg.PLOT_LSTAR and not lstar_igrf
    uses_external = lstar_ext or cfg.PLOT_FOOTPRINTS or cfg.PLOT_PLASMAPAUSE
    # IGRF-only layers do not depend on the time of day
    when = f"{cfg.DATE:%Y-%m-%d %H:%M} UTC" if uses_external or lstar_igrf else f"{cfg.DATE:%Y-%m-%d}"
    title = f"{when}   |   alt = {cfg.MAP_ALT_KM:g} km"
    if uses_external:
        title += f"   |   ext. field: {cfg.EXTERNAL_MODEL}"
    if cfg.PLOT_LM:
        title += "   |   lines: McIlwain L (IGRF)"
    if lstar_igrf:
        title += "   |   L*: IGRF only"
    ax.set_title(title, fontsize=cfg.FONT_SIZE)
    return fig, ax


# =============================================================================
# SECTION 10 - MAIN
# =============================================================================
def parse_args(cfg):
    """Optional command-line overrides of the Config block."""
    # __doc__ can be None or a single line in notebooks (Jupyter/Spyder cells),
    # so never index it blindly.
    doc_lines = (__doc__ or "").strip().split("\n")
    desc = doc_lines[0].strip() if doc_lines and doc_lines[0].strip() else "Global geomagnetic field map"
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--date", help="UTC, e.g. 2015-03-17T12:00")
    p.add_argument("--layers", help="comma list from B,LM,LSTAR,FOOT,PP  (or 'all')")
    p.add_argument("--alt", type=float, help="map altitude in km")
    p.add_argument("--model", help="external field model (T89, T96, T01, T01STORM, T05)")
    p.add_argument("--lstar-field", help="field used for L*: IGRF (internal only) or EXTERNAL")
    p.add_argument("--qd-dir", help="folder for the Qin-Denton files")
    p.add_argument("--diagnose", action="store_true",
                   help="print L*/footpoint diagnostics instead of plotting")
    p.add_argument("--output", help="output file name")
    p.add_argument("--output-dir", help="folder where the figure is saved")
    p.add_argument("--show", action="store_true", help="open the figure window")
    a, _unknown = p.parse_known_args()   # ignores extra args (Jupyter/Spyder)
    if a.date:
        cfg = replace(cfg, DATE=datetime.fromisoformat(a.date))
    if a.layers:
        want = {s.strip().upper() for s in a.layers.split(",")}
        if "ALL" in want:
            want = {"B", "LM", "LSTAR", "FOOT", "PP"}
        cfg = replace(cfg, PLOT_B="B" in want, PLOT_LM="LM" in want,
                      PLOT_LSTAR="LSTAR" in want, PLOT_FOOTPRINTS="FOOT" in want, PLOT_PLASMAPAUSE="PP" in want)
    if a.alt is not None:
        cfg = replace(cfg, MAP_ALT_KM=a.alt)
    if a.model:
        cfg = replace(cfg, EXTERNAL_MODEL=a.model.strip().upper())
    if a.lstar_field:
        cfg = replace(cfg, LSTAR_FIELD=a.lstar_field.strip().upper())
    if a.qd_dir:
        cfg = replace(cfg, QD_DIR=a.qd_dir)
    if a.diagnose:
        cfg = replace(cfg, DIAGNOSE_LSTAR=True)
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.output_dir:
        cfg = replace(cfg, OUTPUT_DIR=a.output_dir)
    if a.show:
        cfg = replace(cfg, SHOW=True)
    return cfg


def default_output_dir():
    """
    Folder of this script in Google Drive (macOS); "figures" on other systems.
    The "*" avoids writing the account e-mail in the code.
    """
    if sys.platform != "darwin":
        return Path("figures")
    found = list((Path.home() / "Library" / "CloudStorage").glob(
        "GoogleDrive-*/Meu Drive/ParticlePrecipitation-Results/figures"))
    if len(found) != 1:
        raise FileNotFoundError(
            f"Expected 1 figures folder in Google Drive, found {len(found)}.  Is Google "
            "Drive running?  Otherwise set Config.OUTPUT_DIR to a local folder.")
    return found[0] / "global_field_map"


def auto_stem(cfg):
    """File name (no extension) with the line layers, the altitude and the date."""
    lines = "".join(f"_{n}" for n, on in (("Lm", cfg.PLOT_LM), ("Lstar", cfg.PLOT_LSTAR)) if on)
    needs_time = cfg.PLOT_LSTAR or cfg.PLOT_FOOTPRINTS or cfg.PLOT_PLASMAPAUSE
    return (f"global_geomagnetic_field{lines}_{cfg.MAP_ALT_KM:g}km_"
            + cfg.DATE.strftime("%Y%m%d_%H%M" if needs_time else "%Y%m%d"))


def main():
    cfg = parse_args(Config())
    if cfg.DIAGNOSE_LSTAR:
        diagnose_lstar(cfg)
        return
    # Folder first: without Google Drive, stop before the calculation
    output_dir = Path(cfg.OUTPUT_DIR).expanduser() if cfg.OUTPUT_DIR else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, _ax = build_map(cfg)
    stem = auto_stem(cfg)
    for name in ([cfg.OUTPUT] if cfg.OUTPUT else [f"{stem}.png", f"{stem}.pdf"]):
        fig.savefig(output_dir / name, dpi=cfg.DPI, bbox_inches="tight")
        print(f"Figure saved successfully: {(output_dir / name).resolve()}")
    if cfg.SHOW:
        plt.show()


if __name__ == "__main__":
    main()

# %%
