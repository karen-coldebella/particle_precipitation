#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
proba_v_lstar_time.py
=====================
Download PROBA-V / EPT data from the ESA Space Weather portal (CSR, product
r=109) and make a multi-panel "L*-time" figure of the electron flux.

    x axis  : time (UTC)
    y axis  : L* (computed with IRBEM) - or the L column of the file
    colour  : electron flux (log scale)
    panels  : one per EPT electron channel (default: e-fl-00 ... e-fl-03)

Workflow
--------
    1. DOWNLOAD  the daily files of the requested period from the portal
                 (log-in with your ESA SWE account).  Files already in
                 DATA_DIR are not downloaded again.
    2. READ      the ASCII files (92 columns, no header, see Config.COLUMNS).
    3. BIN       2-s samples are averaged to BIN_S seconds.
    4. L*        computed with IRBEM (SpacePy) from Long/Lat/Rad, IGRF only or
                 IGRF + external field; or the L column of the file.
    5. PLOT      one panel per channel, sharing the time and L* axes.

Quick start (VS Code terminal)
------------------------------
    # 0) test the plotting with synthetic data (no account, no download):
    python proba_v_lstar_time.py --demo

    # 1) give your ESA SWE credentials through environment variables
    #    (never write the password inside the script):
    #       Linux/macOS : export ESA_SWE_USER="you@mail"  ESA_SWE_PASSWORD="..."
    #       Windows PS  : $env:ESA_SWE_USER="you@mail"; $env:ESA_SWE_PASSWORD="..."
    #    If they are not set and you run in a terminal, the script asks for them.

    # 2) download + plot a period (L* with IGRF only):
    python proba_v_lstar_time.py --start 2015-06-21 --end 2015-06-24

    # only download:
    python proba_v_lstar_time.py --start 2015-06-21 --end 2015-06-24 --download-only

    # the download did not find the files? save what the portal answered:
    python proba_v_lstar_time.py --start 2015-06-21 --end 2015-06-24 --download-only --debug

    # you downloaded the files by hand?  put them in ./ept_data and run:
    python proba_v_lstar_time.py --start 2015-06-21 --end 2015-06-24 --no-download

    # other options
    python proba_v_lstar_time.py --start ... --end ... --lstar-source external --model T05
    python proba_v_lstar_time.py --start ... --end ... --lstar-source file      # L from the file (LU)
    python proba_v_lstar_time.py --start ... --end ... --bin-s 20 --mode grid

THE DOWNLOAD PART IS GENERIC AND WAS NOT TESTED AGAINST THE REAL PORTAL
-----------------------------------------------------------------------
The portal pages are behind a log-in, so the exact HTML (file links, URL
parameters) could not be inspected.  The script:
    a) follows the log-in forms (user/password form, then the automatic
       "SAML-style" redirect forms) starting at Config.PORTAL_START_URL;
    b) opens the product viewer (Config.PRODVIEW_URL) month by month and
       looks for links whose address/text contains the date (YYYYMMDD,
       YYYY-MM-DD or YYYY_MM_DD; or YYYYMM for monthly files);
    c) downloads them to DATA_DIR (a link that leads to another HTML page is
       opened once more and searched again).
If it fails, use --debug (pages are saved in ept_download_debug/) and look at
the list of links printed; you can also log in with the browser, copy the
"Cookie" request header (browser developer tools -> Network) into the
environment variable ESA_SWE_COOKIE, or simply download the files by hand
into DATA_DIR.

Required packages
-----------------
    always            : numpy, pandas, matplotlib
    L* from IRBEM     : spacepy          (pip install spacepy)
    L* with T01/T05   : global_field_map.py in the same folder (Qin-Denton
                        driver files, years 1995-2019).
    (the download uses only the Python standard library)

EPT channels (check them)
-------------------------
EPT has 6 electron channels (0.5-8 MeV); the file has e-fl-00 ... e-fl-05.
Published ranges (Winant et al. 2023; Pierrard et al. 2019): ch 1 = 0.5-0.6 MeV,
ch 2 = 0.6-0.7 MeV, ch 5 = 1.0-2.4 MeV, ch 6 = 2.4-8 MeV.  Assumed here: the
index 00..05 follows the channel order 1..6, so 0.5 -> 1 MeV = e-fl-00..03.
Ranges of ch 3 and ch 4 were not found: fill CHANNEL_LABELS from the product
documentation.

Assumptions to check
--------------------
  * FLAG (quality flag) is NOT used unless you set FLAG_KEEP.
  * "Long", "Lat", "Rad" are taken as the satellite position (spherical,
    geocentric); the unit of Rad (m, km or Re) is detected from its values.
  * LU / LI are NOT assumed to be L*: they are used only if you choose
    --lstar-source file, and then the axis label says so.
  * L* is computed for a pitch angle of 90 deg (PITCH_ANGLE_DEG).
  * Flux units are only a label (FLUX_UNITS).

All times are UTC.  Distances in Earth radii (Re = 6371.2 km, as in IRBEM).
"""

#%%
# =============================================================================
# SECTION 0 - IMPORTS
# =============================================================================
import argparse
import getpass
import hashlib
import http.cookiejar
import json
import os
import pickle
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm

RE_KM = 6371.2                 # Earth radius used by IRBEM
IRBEM_NO_EXTERNAL = "0"        # IRBEM name for "internal field (IGRF) only"

# Columns of the PROBA-V/EPT ASCII product, in file order (92 columns).
EPT_COLUMNS = (
    "Y", "M", "D", "H", "MI", "S", "mS", "AMJD", "FLAG",
    "e-fl-00", "e-fl-01", "e-fl-02", "e-fl-03", "e-fl-04", "e-fl-05",
    "p-fl-00", "p-fl-01", "p-fl-02", "p-fl-03", "p-fl-04", "p-fl-05", "p-fl-06",
    "p-fl-07", "p-fl-08", "p-fl-09",
    "He-fl-00", "He-fl-01", "He-fl-02", "He-fl-03", "He-fl-04",
    "He-fl-05", "He-fl-06", "He-fl-07", "He-fl-08", "He-fl-09",
    "e-dfl-00", "e-dfl-01", "e-dfl-02", "e-dfl-03", "e-dfl-04", "e-dfl-05",
    "p-dfl-00", "p-dfl-01", "p-dfl-02", "p-dfl-03", "p-dfl-04",
    "p-dfl-05", "p-dfl-06", "p-dfl-07", "p-dfl-08", "p-dfl-09",
    "He-dfl-00", "He-dfl-01", "He-dfl-02", "He-dfl-03", "He-dfl-04", "He-dfl-05",
    "He-dfl-06", "He-dfl-07", "He-dfl-08", "He-dfl-09",
    "e-Nit", "p-Nit", "He-Nit", "e-Chi2", "p-Chi2", "He-Chi2",
    "Pitch", "B", "Bvec-0", "Bvec-1", "Bvec-2", "Long", "Lat", "Rad",
    "PitchU", "BvecU-0", "BvecU-1", "BvecU-2", "BU", "LU", "Rinv",
    "Lat_mag", "Lat_inv", "MLTU",
    "PitchI", "BvecI-0", "BvecI-1", "BvecI-2", "BI", "LI", "MLTI",
)

#%%
# =============================================================================
# SECTION 1 - CONFIGURATION  (the only place you normally edit)
# =============================================================================
@dataclass
class Config:
    # ---- period (required for the download) --------------------------------
    START: Optional[datetime] = None     # e.g. datetime(2015, 6, 21)
    END: Optional[datetime] = None       # e.g. datetime(2015, 6, 24)

    # ---- local data ---------------------------------------------------------
    DATA_DIR: str = "ept_data"           # downloaded / hand-placed files live here
    DATA_FILE: str = ""                  # a single file; empty = use DATA_DIR
    COLUMNS: tuple = EPT_COLUMNS         # column names, in file order

    # ---- variables used (names from COLUMNS) -------------------------------
    TIME_COLS: tuple = ("Y", "M", "D", "H", "MI", "S", "mS")   # year ... millisecond
    FLUX_VARS: tuple = ("e-fl-00", "e-fl-01", "e-fl-02", "e-fl-03")
    # One label per panel; fill in e-fl-02 / e-fl-03 from the product documentation.
    CHANNEL_LABELS: tuple = ("e-fl-00: 0.5-0.6 MeV", "e-fl-01: 0.6-0.7 MeV",
                             "e-fl-02: (fill in range)", "e-fl-03: (fill in range)")
    FLUX_UNITS: str = "flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$]"   # CHECK in the documentation
    FILL_ABOVE: float = 1e30             # flux >= this is a fill value -> NaN
    LAT_VAR: str = "Lat"                 # satellite latitude  [deg]
    LON_VAR: str = "Long"                # satellite longitude [deg]
    RAD_VAR: str = "Rad"                 # radial distance (unit detected automatically)
    FLAG_VAR: str = "FLAG"
    FLAG_KEEP: Optional[tuple] = None    # e.g. (0,) keeps only FLAG == 0.  None = no filtering
    L_FILE_VAR: str = "LU"               # L column used with LSTAR_SOURCE = "file"
    L_FILE_LABEL: str = "L (file column LU)"

    # ---- download -----------------------------------------------------------
    AUTO_DOWNLOAD: bool = True           # download the days that are not in DATA_DIR
    PORTAL_START_URL: str = "https://swe.ssa.esa.int/csr-ept-r109-federated"
    # Product viewer.  {y}=year {m}=month {d}=day {ymd}=YYYYMMDD ; 0 = "all".
    PRODVIEW_URL: str = ("https://sso-csr-ucl-ac-be.content.swe.s2p.esa.int/"
                         "prodview.php?r=109&y={y}&m={m}&d={d}&ymd={ymd}&vc=0")
    LOGIN_MAX_STEPS: int = 12
    REQUEST_TIMEOUT_S: int = 120
    REQUEST_DELAY_S: float = 1.0         # pause between requests (be gentle with the server)
    DOWNLOAD_DEBUG: bool = False         # save the HTML pages received (see DEBUG_DIR)
    DEBUG_DIR: str = "ept_download_debug"

    # ---- L* -----------------------------------------------------------------
    #   "igrf"     -> compute with IRBEM, internal field only (fast, no drivers)
    #   "external" -> compute with IRBEM, IGRF + EXTERNAL_MODEL (slower; needs
    #                 global_field_map.py for the Qin-Denton drivers, 1995-2019)
    #   "file"     -> use the column L_FILE_VAR as it is (NOT necessarily L*)
    LSTAR_SOURCE: str = "igrf"
    EXTERNAL_MODEL: str = "T05"          # T01, T01STORM, T05 (Qin-Denton) or T89/T96 (OMNI2)
    QD_DIR: str = "QinDenton"            # folder of the Qin-Denton files
    PITCH_ANGLE_DEG: float = 90.0        # pitch angle used for L*
    BIN_S: int = 60                      # average the 2-s data to this cadence [s]
    LSTAR_CHUNK: int = 200               # points per IRBEM call (progress + cache unit)
    CACHE_DIR: str = ".proba_cache"      # L* results are cached here

    # ---- figure -------------------------------------------------------------
    PLOT_MODE: str = "grid"              # "grid" (time x L* map) or "scatter" (every point)
    TIME_BIN_H: Optional[float] = None   # grid: time-bin width [h]. None = auto (>= 1 orbit)
    L_BIN: float = 0.1                   # grid: L* bin width.  L* changes fast at high latitude:
                                         # with L_BIN = 0.1 use BIN_S <= 20-30 s, or raise L_BIN to 0.2
    Y_LIM: tuple = (1.0, 6.0)            # L* range shown
    CMAP: str = "viridis"
    BAD_COLOR: str = "#e6e6e6"           # colour of bins without data
    CLIM_PERCENTILES: tuple = (1.0, 99.5)  # colour limits = these percentiles of the flux
    SHARED_COLORBAR: bool = False        # True: same colour scale + one colorbar for all panels
    SCATTER_SIZE: float = 3.0            # marker size in "scatter" mode
    OUTPUT: str = "proba_v_lstar_time.png"
    DPI: int = 200
    SHOW: bool = False

    # ---- demo ---------------------------------------------------------------
    DEMO_DIR: str = "ept_demo"


#%%
# =============================================================================
# SECTION 2 - FILE NAMES AND DATES  (which file belongs to which day)
# =============================================================================
# The real file names are not known, so the date is searched inside the name
# (or inside a link): YYYYMMDD, YYYY-MM-DD, YYYY_MM_DD  -> a daily file;
# YYYYMM / YYYY-MM / YYYY_MM (no day)                  -> a monthly file.
_DAY_RE = re.compile(r"(?<!\d)(20\d{2})[-_]?(0[1-9]|1[0-2])[-_]?(0[1-9]|[12]\d|3[01])(?!\d)")
_MONTH_RE = re.compile(r"(?<!\d)(20\d{2})[-_]?(0[1-9]|1[0-2])(?!\d)")


def day_in_text(text):
    """date found as a day in `text`, or None."""
    m = _DAY_RE.search(text)
    return date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def month_in_text(text):
    """(year, month) found as a month in `text` (only if there is no day), or None."""
    if _DAY_RE.search(text):
        return None
    m = _MONTH_RE.search(text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def wanted_days(cfg):
    """List of dates from START to END (inclusive); [] if the period is not set."""
    if cfg.START is None or cfg.END is None:
        return []
    d0, d1 = cfg.START.date(), cfg.END.date()
    return [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]


_DATA_EXT = {".txt", ".dat", ".csv", ".asc", ".tab", ".gz", ".zip", ".bz2", ".xz", ""}


def local_files(data_dir):
    """Data-like files in `data_dir` (recursive), sorted by name."""
    p = Path(data_dir)
    if not p.exists():
        return []
    return sorted(f for f in p.rglob("*")
                  if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in _DATA_EXT)


def _manifest_path(data_dir):
    return Path(data_dir) / ".downloaded.json"


def _read_manifest(data_dir):
    """{ 'YYYY-MM-DD': [file names] } of what this script has downloaded."""
    f = _manifest_path(data_dir)
    return json.loads(f.read_text()) if f.exists() else {}


def _write_manifest(data_dir, manifest):
    _manifest_path(data_dir).write_text(json.dumps(manifest, indent=1, sort_keys=True))


def days_available(cfg, files, manifest):
    """Days of the period for which a local file exists (by name or by the manifest)."""
    days = set(wanted_days(cfg))
    have = {d for d in days if d.isoformat() in manifest}
    for f in files:
        d = day_in_text(f.name)
        if d is not None:
            have.add(d)
            continue
        ym = month_in_text(f.name)
        if ym is not None:                           # monthly file covers the whole month
            have |= {x for x in days if (x.year, x.month) == ym}
    return have & days


def files_for_period(cfg, files, manifest):
    """
    Files to read for the requested period.  A file whose name carries a date
    outside the period is skipped; a file without a date in its name is
    always read (its rows are cut to START/END afterwards).
    """
    days = set(wanted_days(cfg))
    if not days:
        return list(files)
    manifest_files = {n for names in manifest.values() for n in names}
    months = {(d.year, d.month) for d in days}
    out = []
    for f in files:
        d = day_in_text(f.name)
        ym = month_in_text(f.name)
        if d is not None:
            keep = d in days
        elif ym is not None:
            keep = ym in months
        else:
            keep = True
        if f.name in manifest_files and d is None and ym is None:
            keep = True
        if keep:
            out.append(f)
    return out


#%%
# =============================================================================
# SECTION 3 - DOWNLOAD FROM THE ESA SWE PORTAL  (standard library only)
# =============================================================================
_UA = "Mozilla/5.0 (compatible; ept-downloader/1.0)"
_SKIP_INPUT_TYPES = {"submit", "button", "image", "reset", "file", "checkbox", "radio"}
_SAML_FIELDS = {"SAMLResponse", "SAMLRequest", "RelayState", "wresult", "wa", "wctx",
                "code", "id_token", "state", "session_state"}


class _FormParser(HTMLParser):
    """Collects the <form> elements of a page with their <input> fields."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.forms, self._cur = [], None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form":
            self._cur = dict(action=a.get("action") or "", method=(a.get("method") or "get").lower(),
                             inputs=[])
            self.forms.append(self._cur)
        elif tag == "input" and self._cur is not None:
            self._cur["inputs"].append(dict(name=a.get("name"), type=(a.get("type") or "text").lower(),
                                            value=a.get("value") or ""))

    def handle_endtag(self, tag):
        if tag == "form":
            self._cur = None


class _LinkParser(HTMLParser):
    """Collects (href, text) of every <a> element."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links, self._href, self._text = [], None, []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href, self._text = dict(attrs).get("href"), []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._text).split())))
            self._href = None


def parse_forms(html):
    p = _FormParser()
    p.feed(html)
    return p.forms


def parse_links(html):
    p = _LinkParser()
    p.feed(html)
    return [(h, t) for h, t in p.links
            if h and not h.startswith(("#", "javascript:", "mailto:"))]


def _has_password_form(html):
    return any(i["type"] == "password" for f in parse_forms(html) for i in f["inputs"])


def get_credentials():
    """User/password from ESA_SWE_USER / ESA_SWE_PASSWORD, or asked in the terminal."""
    user, pwd = os.environ.get("ESA_SWE_USER", ""), os.environ.get("ESA_SWE_PASSWORD", "")
    if user and pwd:
        return user, pwd
    if sys.stdin is not None and sys.stdin.isatty():
        return input("ESA SWE login (user / e-mail): ").strip(), getpass.getpass("Password: ")
    raise RuntimeError("No credentials: set the environment variables ESA_SWE_USER and "
                       "ESA_SWE_PASSWORD (or ESA_SWE_COOKIE), or run in a terminal "
                       "so that they can be typed.")


class PortalSession:
    """HTTP session with cookies: log-in, month listings and file download."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cj = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self.opener.addheaders = [("User-Agent", _UA)]
        self._n_debug = 0

    # ---- low level ----------------------------------------------------------
    def open(self, url, data=None):
        body = urllib.parse.urlencode(data).encode() if data is not None else None
        req = urllib.request.Request(url, data=body)
        if body is not None:
            req.add_header("Content-Type", "application/x-www-form-urlencoded")
        time.sleep(self.cfg.REQUEST_DELAY_S)
        return self.opener.open(req, timeout=self.cfg.REQUEST_TIMEOUT_S)

    def get_text(self, url, data=None, tag="page"):
        with self.open(url, data) as resp:
            raw = resp.read()
            html = raw.decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
            final = resp.geturl()
        self._debug(tag, final, html)
        return final, html

    def _debug(self, tag, url, html):
        if not self.cfg.DOWNLOAD_DEBUG:
            return
        d = Path(self.cfg.DEBUG_DIR)
        d.mkdir(exist_ok=True)
        self._n_debug += 1
        f = d / f"{self._n_debug:03d}_{re.sub(r'[^A-Za-z0-9]+', '_', tag)}.html"
        f.write_text(f"<!-- {url} -->\n{html}", encoding="utf-8")
        print(f"  [debug] saved {f}  ({url})")

    # ---- authentication -----------------------------------------------------
    def set_cookies(self, cookie_header, host):
        """Use cookies copied from a browser session ('a=b; c=d') for `host`."""
        for pair in cookie_header.split(";"):
            if "=" not in pair:
                continue
            name, value = pair.strip().split("=", 1)
            self.cj.set_cookie(http.cookiejar.Cookie(
                0, name, value, None, False, host, False, False, "/", True, False,
                None, True, None, None, {}))

    @staticmethod
    def _form_data(form):
        return {i["name"]: i["value"] for i in form["inputs"]
                if i["name"] and i["type"] not in _SKIP_INPUT_TYPES}

    def login(self, user, password):
        """
        Starting at PORTAL_START_URL, follow redirects and forms until a page
        without a password form is reached:
          * a form with a password field  -> fill user/password and submit;
          * a form with SAML/OIDC hidden fields (automatic redirect page) -> submit it.
        """
        url, html = self.get_text(self.cfg.PORTAL_START_URL, tag="login_start")
        for step in range(self.cfg.LOGIN_MAX_STEPS):
            forms = parse_forms(html)
            pw = [f for f in forms if any(i["type"] == "password" for i in f["inputs"])]
            if pw:
                form = pw[0]
                data = self._form_data(form)
                for i in form["inputs"]:
                    if i["type"] == "password" and i["name"]:
                        data[i["name"]] = password
                user_fields = [i["name"] for i in form["inputs"]
                               if i["name"] and i["type"] in ("text", "email")]
                if not user_fields:
                    raise RuntimeError("Log-in form has no user-name field.")
                data[user_fields[0]] = user
            else:
                auto = [f for f in forms
                        if any(i["name"] in _SAML_FIELDS for i in f["inputs"])]
                if not auto:
                    break                                   # nothing more to submit
                form = auto[0]
                data = self._form_data(form)
            action = urllib.parse.urljoin(url, form["action"] or url)
            if form["method"] == "post":
                url, html = self.get_text(action, data, tag=f"login_step{step + 1}")
            else:
                sep = "&" if "?" in action else "?"
                url, html = self.get_text(action + sep + urllib.parse.urlencode(data),
                                          tag=f"login_step{step + 1}")
        if _has_password_form(html):
            raise RuntimeError("Log-in failed: the portal is still asking for the password "
                               "(wrong credentials, or a log-in step this script does not "
                               "understand).  Run with --debug, or use ESA_SWE_COOKIE.")
        print(f"Log-in finished at {url}")

    # ---- listing and download ----------------------------------------------
    def listing(self, url):
        """Absolute (url, text) of every link of a page of the product viewer."""
        final, html = self.get_text(url, tag="listing")
        if _has_password_form(html):
            raise RuntimeError("The portal asked for the log-in again (session / cookie not valid).")
        return [(urllib.parse.urljoin(final, h), t) for h, t in parse_links(html)]

    @staticmethod
    def _name_from_url(url):
        parts = urllib.parse.urlparse(url)
        q = urllib.parse.parse_qs(parts.query)
        for key in ("file", "f", "fn", "filename", "name", "path"):
            if key in q and q[key]:
                return Path(urllib.parse.unquote(q[key][0])).name
        base = Path(urllib.parse.unquote(parts.path)).name
        if base and "." in base and not base.endswith((".php", ".html", ".htm", ".asp", ".aspx")):
            return base
        return "ept_" + hashlib.sha1(url.encode()).hexdigest()[:10] + ".txt"

    def fetch(self, url, data_dir, accept, depth=0):
        """
        Download `url` into data_dir.  If it is an HTML page instead of a file,
        look in it for links accepted by `accept(text)` and fetch those (max
        depth 2).  Returns the list of saved files.
        """
        with self.open(url) as resp:
            ctype = resp.headers.get_content_type()
            final = resp.geturl()
            if ctype in ("text/html", "application/xhtml+xml"):
                html = resp.read().decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
                self._debug("drill", final, html)
                if _has_password_form(html):
                    raise RuntimeError("The portal asked for the log-in again.")
                saved = []
                if depth < 2:
                    for h, t in parse_links(html):
                        nu = urllib.parse.urljoin(final, h)
                        if nu != url and accept(urllib.parse.unquote(nu) + " " + t):
                            saved += self.fetch(nu, data_dir, accept, depth + 1)
                return saved
            name = resp.headers.get_filename() or self._name_from_url(final)
            name = re.sub(r"[^\w.\-]+", "_", name)
            dest = Path(data_dir) / name
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(dest)
            print(f"  downloaded {dest.name}  ({dest.stat().st_size / 1e6:.1f} MB)")
            return [dest]


def _candidates(links, missing):
    """
    Links that belong to a missing day.  Returns (url, kind, key) with kind
    'day' (key = date) or 'month' (key = (year, month)); a link with a day wins
    over a link with a month only.
    """
    missing = set(missing)
    months = {(d.year, d.month) for d in missing}
    out, seen = [], set()
    for url, text in links:
        key_text = urllib.parse.unquote(url) + " " + text
        d = day_in_text(key_text)
        if d is not None and d in missing:
            kind, key = "day", d
        else:
            ym = month_in_text(key_text)
            if ym is None or ym not in months:
                continue
            kind, key = "month", ym
        if url not in seen:
            seen.add(url)
            out.append((url, kind, key))
    return out


def download_missing(cfg, missing, data_dir, manifest):
    """
    Log in and download the files of the `missing` days.  Updates `manifest`.
    Returns the set of days still missing afterwards.
    """
    host = urllib.parse.urlparse(cfg.PRODVIEW_URL).netloc
    sess = PortalSession(cfg)
    cookie = os.environ.get("ESA_SWE_COOKIE", "")
    if cookie:
        print("Using the cookies of ESA_SWE_COOKIE (no log-in).")
        sess.set_cookies(cookie, host)
    else:
        user, pwd = get_credentials()
        sess.login(user, pwd)

    missing = set(missing)

    def mark(kind, key, files):
        names = [f.name for f in files]
        if not names:
            return
        days = ({key} if kind == "day"
                else {d for d in missing if (d.year, d.month) == key})
        for d in days:
            manifest.setdefault(d.isoformat(), [])
            manifest[d.isoformat()] += [n for n in names if n not in manifest[d.isoformat()]]
        missing.difference_update(days)
        _write_manifest(data_dir, manifest)

    def accept_factory(kind, key):
        if kind == "day":
            return lambda text: day_in_text(text) == key
        return lambda text: month_in_text(text) == key or day_in_text(text) is not None

    def run_listing(url, targets):
        print(f"Listing {url}")
        links = sess.listing(url)
        cands = _candidates(links, targets)
        if not cands:
            shown = [t or u for u, t in links][:25]
            print(f"  no link with the wanted date; {len(links)} link(s) found, first ones: {shown}")
        for cand_url, kind, key in cands:
            try:
                files = sess.fetch(cand_url, data_dir, accept_factory(kind, key))
            except Exception as err:
                print(f"  could not fetch {cand_url}: {type(err).__name__}: {err}")
                continue
            mark(kind, key, files)

    # 1) one listing per month
    for (y, m) in sorted({(d.year, d.month) for d in missing}):
        todo = {d for d in missing if (d.year, d.month) == (y, m)}
        run_listing(cfg.PRODVIEW_URL.format(y=y, m=m, d=0, ymd=0), todo)

    # 2) days not found yet: ask for the day directly (two URL styles)
    for d in sorted(missing):
        if d not in missing:
            continue
        for url in (cfg.PRODVIEW_URL.format(y=d.year, m=d.month, d=d.day, ymd=0),
                    cfg.PRODVIEW_URL.format(y=d.year, m=d.month, d=0, ymd=d.strftime("%Y%m%d"))):
            if d not in missing:
                break
            try:
                run_listing(url, {d})
            except Exception as err:
                print(f"  listing failed: {type(err).__name__}: {err}")
    return missing


def ensure_data(cfg):
    """
    Return the list of local files to read, downloading the missing days first
    (if cfg.AUTO_DOWNLOAD and the period is set).
    """
    if cfg.DATA_FILE:
        return [Path(cfg.DATA_FILE)]
    data_dir = Path(cfg.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(data_dir)
    days = wanted_days(cfg)
    files = local_files(data_dir)

    if days and cfg.AUTO_DOWNLOAD:
        missing = set(days) - days_available(cfg, files, manifest)
        if missing:
            print(f"{len(missing)} of {len(days)} day(s) not in '{data_dir}': downloading...")
            still = download_missing(cfg, missing, data_dir, manifest)
            if still:
                warnings.warn("Not downloaded: " + ", ".join(d.isoformat() for d in sorted(still))
                              + ".  Use --debug, or download these days by hand into "
                              f"'{data_dir}'.")
            files = local_files(data_dir)
        else:
            print(f"All {len(days)} day(s) already in '{data_dir}'.")
    chosen = files_for_period(cfg, files, manifest)
    if not chosen:
        raise FileNotFoundError(f"No data file for the period in '{data_dir}'.  Set START/END "
                                "(--start/--end) for an automatic download, or put the files there.")
    return chosen


#%%
# =============================================================================
# SECTION 4 - READING THE EPT ASCII FILES
# =============================================================================
def needed_columns(cfg):
    """Names of the columns that must be read, without repetition."""
    cols = list(cfg.TIME_COLS) + list(cfg.FLUX_VARS)
    if cfg.LSTAR_SOURCE == "file":
        cols.append(cfg.L_FILE_VAR)
    else:
        cols += [cfg.LAT_VAR, cfg.LON_VAR, cfg.RAD_VAR]
    if cfg.FLAG_KEEP is not None:
        cols.append(cfg.FLAG_VAR)
    out = list(dict.fromkeys(cols))
    unknown = [c for c in out if c not in cfg.COLUMNS]
    if unknown:
        raise KeyError(f"Not in Config.COLUMNS: {unknown}")
    return out


def _read_table(path, usecols=None, nrows=None):
    return pd.read_csv(path, sep=r"\s+", header=None, comment="#", usecols=usecols,
                       nrows=nrows, on_bad_lines="skip")


def build_time(df, time_cols):
    """datetime64[ns] (UTC) from the year, month, day, hour, minute, second, ms columns."""
    vals = df[list(time_cols)].to_numpy(dtype=float)
    ok = np.isfinite(vals).all(axis=1) & (vals[:, 0] > 1900)
    t = np.full(len(df), np.datetime64("NaT"), dtype="datetime64[ns]")
    if ok.any():
        parts = pd.DataFrame(vals[ok, :6].astype("int64"),
                             columns=["year", "month", "day", "hour", "minute", "second"])
        tt = pd.to_datetime(parts) + pd.to_timedelta(vals[ok, 6], unit="ms")
        t[ok] = tt.to_numpy().astype("datetime64[ns]")
    return t


def radius_to_re(rad):
    """
    Radial distance of the satellite in Re from the column `Rad`, whose unit
    is not documented here: detected from the values (median).
        > 1e5 -> metres (radius)     3000..1e5 -> km (radius)
        100..3000 -> km (ALTITUDE)   < 100 -> Re (radius)
    """
    r = np.nanmedian(rad)
    if r > 1e5:
        out, unit = rad / 1000.0 / RE_KM, "metres, radius"
    elif r > 3000:
        out, unit = rad / RE_KM, "km, radius"
    elif r > 100:
        out, unit = (rad + RE_KM) / RE_KM, "km, altitude"
    else:
        out, unit = rad, "Re, radius"
    print(f"'Rad' median = {r:g} -> interpreted as {unit} "
          f"(median radius {np.nanmedian(out):.3f} Re; PROBA-V should be ~1.13 Re)")
    return out


def read_ept_files(cfg, files):
    """
    Read the ASCII files into one dict: time, flux (N, n_channels) [NaN = invalid],
    lat, lon, rad (Re) or lstar (depending on LSTAR_SOURCE).
    Only the needed columns are read (the files have 92).
    """
    need = needed_columns(cfg)
    cols = list(cfg.COLUMNS)
    idx = sorted(cols.index(c) for c in need)
    names = [cols[i] for i in idx]
    frames = []
    for f in files:
        try:
            ncol = _read_table(f, nrows=1).shape[1]
        except pd.errors.EmptyDataError:
            warnings.warn(f"{f.name}: empty file, skipped.")
            continue
        if ncol != len(cols):
            raise ValueError(f"{f.name} has {ncol} columns but Config.COLUMNS has {len(cols)}.  "
                             "Is this a data file (no header text)?  Fix Config.COLUMNS or the file.")
        try:
            df = _read_table(f, usecols=idx)
        except ValueError as err:
            raise ValueError(f"Could not read {f.name} as numbers ({err}).  "
                             "Does it contain header lines that do not start with '#'?") from err
        df.columns = names                        # usecols returns the columns in file order
        frames.append(df)
        print(f"  read {f.name}: {len(df)} rows")
    if not frames:
        raise ValueError("No data could be read.")
    df = pd.concat(frames, ignore_index=True)

    if cfg.FLAG_KEEP is not None:
        df = df[df[cfg.FLAG_VAR].isin(cfg.FLAG_KEEP)].reset_index(drop=True)

    flux = df[list(cfg.FLUX_VARS)].to_numpy(dtype=float).copy()
    if flux.shape[1] != len(cfg.CHANNEL_LABELS):
        raise ValueError(f"{flux.shape[1]} flux channels but {len(cfg.CHANNEL_LABELS)} "
                         "CHANNEL_LABELS: they must have the same length.")
    flux[(~np.isfinite(flux)) | (flux < 0) | (flux >= cfg.FILL_ABOVE)] = np.nan

    out = dict(time=build_time(df, cfg.TIME_COLS), flux=flux, lat=None, lon=None, rad=None, lstar=None)
    if cfg.LSTAR_SOURCE == "file":
        L = df[cfg.L_FILE_VAR].to_numpy(dtype=float).copy()
        L[(L <= 0) | (L > 50) | ~np.isfinite(L)] = np.nan
        out["lstar"] = L
    else:
        lat = df[cfg.LAT_VAR].to_numpy(dtype=float).copy()
        lon = df[cfg.LON_VAR].to_numpy(dtype=float).copy()
        rad = radius_to_re(df[cfg.RAD_VAR].to_numpy(dtype=float).copy())
        bad = (np.abs(lat) > 90) | ~np.isfinite(lat) | ~np.isfinite(lon) | ~np.isfinite(rad) | (rad < 1.0)
        lat[bad] = lon[bad] = rad[bad] = np.nan
        out.update(lat=lat, lon=lon, rad=rad)
    return out


def select_window(cfg, d):
    """Sort by time, drop NaT / repeated times and keep START <= t <= END."""
    t = d["time"]
    keep = ~np.isnat(t)
    if cfg.START is not None:
        keep &= t >= np.datetime64(cfg.START, "ns")
    if cfg.END is not None:
        keep &= t <= np.datetime64(cfg.END, "ns")
    idx = np.where(keep)[0]
    if idx.size == 0:
        raise ValueError("No data inside the requested time window.")
    idx = idx[np.argsort(t[idx], kind="stable")]
    _, first = np.unique(t[idx], return_index=True)       # drop duplicated time stamps
    idx = idx[np.sort(first)]
    return {k: (None if v is None else v[idx]) for k, v in d.items()}


#%%
# =============================================================================
# SECTION 5 - TIME BINNING
# =============================================================================
def bin_samples(d, bin_s):
    """
    Average the flux in time bins of `bin_s` seconds (NaN-aware) and take the
    position / L of the sample in the MIDDLE of each bin (longitude cannot be
    averaged across the +-180 deg line, and L* varies fast along the orbit).
    `d` must be sorted by time.  Returns a dict with one entry per bin.
    """
    t_s = d["time"].astype("datetime64[s]").astype("int64")
    key = (t_s - t_s[0]) // int(bin_s)
    _, start, counts = np.unique(key, return_index=True, return_counts=True)
    mid = start + counts // 2                       # bins are contiguous (data sorted)

    flux = d["flux"]
    fin = np.isfinite(flux)
    sums = np.add.reduceat(np.where(fin, flux, 0.0), start, axis=0)
    cnt = np.add.reduceat(fin.astype(float), start, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, sums / cnt, np.nan)

    out = dict(time=d["time"][mid], flux=mean)
    for k in ("lat", "lon", "rad", "lstar"):
        out[k] = None if d[k] is None else d[k][mid]
    return out


#%%
# =============================================================================
# SECTION 6 - L*  (computed with IRBEM, or the file column)
# =============================================================================
def disk_cache(cfg, key, compute):
    """Cache an expensive result on disk, keyed by a JSON-able dict."""
    Path(cfg.CACHE_DIR).mkdir(exist_ok=True)
    name = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    f = Path(cfg.CACHE_DIR) / f"{name}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    result = compute()
    with open(f, "wb") as fh:
        pickle.dump(result, fh)
    return result


def _irbem():
    """Import SpacePy/IRBEM lazily, with a clear message if missing."""
    try:
        import spacepy.irbempy as irb
        import spacepy.coordinates as spc
        import spacepy.time as spt
    except ImportError as err:
        raise ImportError("Computing L* needs SpacePy with IRBEM:  pip install spacepy  "
                          "(or use --lstar-source file)") from err
    return irb, spc, spt


def spherical_to_geo_re(lat_deg, lon_deg, rad_re):
    """Latitude, longitude, radius [Re] -> GEO cartesian [Re].  NaN in -> NaN out."""
    phi, lam = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    return np.column_stack([rad_re * np.cos(phi) * np.cos(lam),
                            rad_re * np.cos(phi) * np.sin(lam),
                            rad_re * np.sin(phi)])


_IRBEM_DRIVER_NAMES = (["Kp", "Dst", "dens", "velo", "Pdyn", "ByIMF", "BzIMF"]
                       + ["G1", "G2", "G3"]
                       + [f"W{i}" for i in range(1, 7)]
                       + [f"Bz{i}" for i in range(1, 7)])


def null_omnivals(n):
    """Dummy driver table (zeros) for the internal-field-only case (extMag '0')."""
    d = {name: np.zeros(n) for name in _IRBEM_DRIVER_NAMES}
    try:
        from spacepy.datamodel import SpaceData
        return SpaceData(d)
    except Exception:
        return d


def get_omnivals(cfg, ticks, ext):
    """
    Driver values for IRBEM.  '0' -> dummy table.  External models reuse
    get_omnivals() of global_field_map.py (Qin-Denton / OMNI2 handling).
    """
    if ext == IRBEM_NO_EXTERNAL:
        return null_omnivals(len(ticks))
    try:
        import global_field_map as gfm
    except ImportError as err:
        raise ImportError("--lstar-source external needs global_field_map.py in the same "
                          "folder (it downloads/reads the Qin-Denton drivers).") from err
    gcfg = gfm.Config(EXTERNAL_MODEL=ext, QD_DIR=cfg.QD_DIR)
    return gfm.get_omnivals(gcfg, ticks, ext)


def compute_lstar(cfg, t, lat, lon, rad_re):
    """
    L* at each (time, lat, lon, radius) with IRBEM, for pitch angle
    cfg.PITCH_ANGLE_DEG.  Field: IGRF only (LSTAR_SOURCE='igrf') or IGRF +
    cfg.EXTERNAL_MODEL ('external').  Done in chunks of cfg.LSTAR_CHUNK points;
    every chunk is cached on disk, so an interrupted run resumes.
    Returns L* [N], NaN where it could not be computed (e.g. open field lines).
    """
    ext = IRBEM_NO_EXTERNAL if cfg.LSTAR_SOURCE == "igrf" else cfg.EXTERNAL_MODEL.upper()
    irb, spc, spt = _irbem()

    xyz = spherical_to_geo_re(lat, lon, rad_re)
    L = np.full(len(t), np.nan)
    idx = np.where(np.isfinite(xyz).all(axis=1))[0]
    chunks = [idx[i:i + cfg.LSTAR_CHUNK] for i in range(0, len(idx), cfg.LSTAR_CHUNK)]
    print(f"Computing L* ({'IGRF' if ext == IRBEM_NO_EXTERNAL else 'IGRF+' + ext}, "
          f"alpha = {cfg.PITCH_ANGLE_DEG:g} deg): {len(idx)} points in {len(chunks)} chunks")
    t_start = time.time()
    for ic, ch in enumerate(chunks):
        t_ch = t[ch].astype("datetime64[s]")
        h = hashlib.sha1()
        h.update(t_ch.astype("int64").tobytes())
        h.update(np.round(xyz[ch], 6).tobytes())
        key = dict(kind="proba_lstar", ext=ext, alpha=cfg.PITCH_ANGLE_DEG, data=h.hexdigest())

        def _calc():
            ticks = spt.Ticktock(list(t_ch.astype(object)), "UTC")
            loci = spc.Coords(xyz[ch], "GEO", "car", units=["Re", "Re", "Re"], ticks=ticks)
            omni = get_omnivals(cfg, ticks, ext)
            out = irb.get_Lstar(ticks, loci, alpha=[cfg.PITCH_ANGLE_DEG],
                                extMag=ext, omnivals=omni)
            v = np.asarray(out["Lstar"], dtype=float)[:, 0]
            v[(v <= 0) | (v > 50) | ~np.isfinite(v)] = np.nan    # IRBEM fill = -1e31
            return v

        L[ch] = disk_cache(cfg, key, _calc)
        print(f"  chunk {ic + 1}/{len(chunks)} done, {time.time() - t_start:.0f} s elapsed",
              flush=True)
    return L


def get_lstar(cfg, b):
    """L (or L*) of the binned samples: from the file or computed."""
    if cfg.LSTAR_SOURCE == "file":
        return b["lstar"]
    if cfg.LSTAR_SOURCE not in ("igrf", "external"):
        raise ValueError("LSTAR_SOURCE must be 'file', 'igrf' or 'external'.")
    return compute_lstar(cfg, b["time"], b["lat"], b["lon"], b["rad"])


def l_axis_label(cfg):
    """y-axis label: 'L*' when computed here, the file label otherwise."""
    return cfg.L_FILE_LABEL if cfg.LSTAR_SOURCE == "file" else "L*"


def lstar_label(cfg):
    """Short text describing how L / L* was obtained (for the title)."""
    if cfg.LSTAR_SOURCE == "file":
        return f"L from file ({cfg.L_FILE_VAR})"
    field = "IGRF" if cfg.LSTAR_SOURCE == "igrf" else f"IGRF+{cfg.EXTERNAL_MODEL}"
    return f"L* {field}, $\\alpha$={cfg.PITCH_ANGLE_DEG:g}$^\\circ$"


#%%
# =============================================================================
# SECTION 7 - FIGURE
# =============================================================================
def grid_mean(tsec, L, flux, t_edges_s, l_edges):
    """
    Mean flux in every (time, L) cell -> array (n_time_bins, n_L_bins), NaN
    where the cell has no sample.  Zeros are included in the mean.
    """
    ok = np.isfinite(tsec) & np.isfinite(L) & np.isfinite(flux)
    bins = [t_edges_s, l_edges]
    cnt, _, _ = np.histogram2d(tsec[ok], L[ok], bins=bins)
    tot, _, _ = np.histogram2d(tsec[ok], L[ok], bins=bins, weights=flux[ok])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = tot / cnt
    mean[cnt == 0] = np.nan
    return mean


def _clim(arrays, percentiles):
    """(vmin, vmax) from the positive finite values of `arrays`; None if there are none."""
    vals = [a[np.isfinite(a) & (a > 0)].ravel() for a in arrays]
    vals = np.concatenate(vals) if vals else np.array([])
    if vals.size == 0:
        return None
    lo, hi = np.percentile(vals, percentiles)
    if hi <= lo:
        hi = lo * 10.0
    return float(lo), float(hi)


def plot_lstar_time(cfg, t, L, flux):
    """
    Multi-panel figure: one panel per energy channel, time on x, L* on y,
    flux as colour (log scale).  t: datetime64[ns] [N], L: [N], flux: [N, nch].
    """
    n_ch = flux.shape[1]
    ymin, ymax = cfg.Y_LIM
    inside = np.isfinite(L) & (L >= ymin) & (L <= ymax)
    if not inside.any():
        raise ValueError(f"No point has L inside Y_LIM = {cfg.Y_LIM}.")

    t0 = (np.datetime64(cfg.START, "ns") if cfg.START is not None
          else t.min().astype("datetime64[h]").astype("datetime64[ns]"))
    t1 = np.datetime64(cfg.END, "ns") if cfg.END is not None else t.max()
    span_s = float((t1 - t0) / np.timedelta64(1, "s"))
    tsec = (t - t0) / np.timedelta64(1, "s")

    cmap = plt.get_cmap(cfg.CMAP).copy()
    cmap.set_bad(cfg.BAD_COLOR)

    # ---- data to draw, per channel -----------------------------------------
    if cfg.PLOT_MODE == "grid":
        # Time-bin width: auto = span / 120, but never below one PROBA-V orbit
        # (~1.7 h), otherwise some bins miss a given L* and show stripes.
        tb_h = cfg.TIME_BIN_H if cfg.TIME_BIN_H else float(np.clip(span_s / 3600 / 120, 1.7, 12))
        t_edges_s = np.arange(0.0, span_s + tb_h * 3600, tb_h * 3600)
        l_edges = np.arange(ymin, ymax + cfg.L_BIN * 0.5, cfg.L_BIN)
        data = [grid_mean(tsec, L, flux[:, k], t_edges_s, l_edges) for k in range(n_ch)]
        t_edges = t0 + t_edges_s.astype("timedelta64[s]")
        print(f"Grid: time bin = {tb_h:g} h, L bin = {cfg.L_BIN:g}")
    elif cfg.PLOT_MODE == "scatter":
        data = [np.where(inside, flux[:, k], np.nan) for k in range(n_ch)]
    else:
        raise ValueError("PLOT_MODE must be 'grid' or 'scatter'.")

    # ---- colour limits ------------------------------------------------------
    if cfg.SHARED_COLORBAR:
        lim = _clim(data, cfg.CLIM_PERCENTILES)
        clims = [lim] * n_ch
    else:
        clims = [_clim([d], cfg.CLIM_PERCENTILES) for d in data]

    # ---- figure -------------------------------------------------------------
    fig, axes = plt.subplots(n_ch, 1, sharex=True, sharey=True, squeeze=False,
                             figsize=(11, 2.3 * n_ch + 1.3), constrained_layout=True)
    axes = axes[:, 0]
    mappable = None
    for k, ax in enumerate(axes):
        ax.set_facecolor(cfg.BAD_COLOR)
        if clims[k] is None:
            warnings.warn(f"{cfg.CHANNEL_LABELS[k]}: no positive flux to plot.")
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")
            continue
        norm = LogNorm(*clims[k])
        if cfg.PLOT_MODE == "grid":
            z = np.ma.masked_where(~(data[k] > 0), data[k])
            pcm = ax.pcolormesh(t_edges, l_edges, z.T, cmap=cmap, norm=norm, shading="flat")
        else:
            sel = inside & np.isfinite(data[k]) & (data[k] > 0)
            order = np.argsort(data[k][sel])            # strongest flux drawn on top
            pcm = ax.scatter(t[sel][order], L[sel][order], c=data[k][sel][order],
                             s=cfg.SCATTER_SIZE, cmap=cmap, norm=norm, linewidths=0,
                             rasterized=True)
        mappable = pcm
        ax.text(0.008, 0.93, cfg.CHANNEL_LABELS[k], transform=ax.transAxes, va="top",
                ha="left", fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
        if not cfg.SHARED_COLORBAR:
            cb = fig.colorbar(pcm, ax=ax, pad=0.01)
            cb.set_label(cfg.FLUX_UNITS, fontsize=8)
    if cfg.SHARED_COLORBAR and mappable is not None:
        cb = fig.colorbar(mappable, ax=list(axes), pad=0.01)
        cb.set_label(cfg.FLUX_UNITS, fontsize=9)

    axes[0].set_ylim(ymin, ymax)
    axes[0].set_xlim(t0, t1)
    loc = mdates.AutoDateLocator(minticks=4, maxticks=9)
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes[-1].set_xlabel("Time (UTC)")
    fig.supylabel(l_axis_label(cfg))
    fig.suptitle(f"PROBA-V / EPT electrons   |   {lstar_label(cfg)}   |   "
                 f"{cfg.BIN_S:g} s averages, {cfg.PLOT_MODE}", fontsize=11)
    return fig


#%%
# =============================================================================
# SECTION 8 - DEMO DATA  (synthetic; only to test the script)
# =============================================================================
def make_demo_files(cfg, start=datetime(2015, 6, 21), days=3, step_s=10):
    """
    Write SYNTHETIC daily files in the real layout (92 whitespace-separated
    columns, no header) into cfg.DEMO_DIR, one file per day (ept_YYYYMMDD.txt).
    Polar 820-km orbit; L is a crude dipole value from the geographic latitude;
    an outer-belt "storm" enhancement starts on day 1.  NOT physical data.
    """
    rng = np.random.default_rng(1)
    cols = list(cfg.COLUMNS)
    col = {c: i for i, c in enumerate(cols)}
    n = int(days * 86400 / step_s)
    t = np.arange(n) * float(step_s)
    period = 101.4 * 60.0
    inc = np.deg2rad(98.7)
    u = 2 * np.pi * t / period
    lat = np.rad2deg(np.arcsin(np.sin(inc) * np.sin(u)))
    lon = np.rad2deg(np.arctan2(np.cos(inc) * np.sin(u), np.cos(u)) - 2 * np.pi * t / 86164.09) % 360.0
    L = (1.0 + 820.0 / RE_KM) / np.cos(np.deg2rad(lat)) ** 2
    L[L > 8] = np.nan

    day = t / 86400.0
    storm = 1.0 / (1.0 + np.exp(-(day - 1.0) / 0.08))
    amp = 1.0 + 40.0 * storm * np.exp(-np.clip(day - 1.3, 0, None) / 1.2)
    lpk = 4.8 - 1.2 * storm
    arr = np.zeros((n, len(cols)))
    when = pd.to_datetime(start) + pd.to_timedelta(t, unit="s")
    arr[:, col["Y"]], arr[:, col["M"]], arr[:, col["D"]] = when.year, when.month, when.day
    arr[:, col["H"]], arr[:, col["MI"]], arr[:, col["S"]] = when.hour, when.minute, when.second
    for k in range(4):
        base = 3e3 * 10 ** (-0.6 * k)
        outer = base * amp * np.exp(-0.5 * ((L - lpk) / 0.7) ** 2)
        inner = 4e2 * 10 ** (-0.5 * k) * np.exp(-0.5 * ((L - 1.6) / 0.25) ** 2)
        f = (outer + inner + 5.0) * np.exp(0.25 * rng.standard_normal(n))
        f[~np.isfinite(L)] = 5.0
        arr[:, col[f"e-fl-0{k}"]] = f
    arr[:, col["Lat"]], arr[:, col["Long"]], arr[:, col["Rad"]] = lat, lon, RE_KM + 820.0   # Rad in km
    arr[:, col["LU"]] = np.where(np.isfinite(L), L, -1e31)

    out_dir = Path(cfg.DEMO_DIR)
    out_dir.mkdir(exist_ok=True)
    fmt = ["%d"] * 6 + ["%.6g"] * (len(cols) - 6)
    fmt[col["mS"]] = "%d"
    ymd = when.strftime("%Y%m%d").to_numpy()
    for d in np.unique(ymd):
        sel = ymd == d
        np.savetxt(out_dir / f"ept_{d}.txt", arr[sel], fmt=fmt)
    return out_dir


#%%
# =============================================================================
# SECTION 9 - MAIN
# =============================================================================
def parse_args(cfg):
    """Optional command-line overrides of the Config block."""
    p = argparse.ArgumentParser(description="PROBA-V/EPT: download + electron flux L*-time panels")
    p.add_argument("--start", help="UTC start, e.g. 2015-06-21 or 2015-06-21T06:00")
    p.add_argument("--end", help="UTC end (inclusive day), e.g. 2015-06-24")
    p.add_argument("--file", help="read this single file instead of DATA_DIR")
    p.add_argument("--data-dir", help="folder of the data files")
    p.add_argument("--download-only", action="store_true", help="download the files and stop")
    p.add_argument("--no-download", action="store_true", help="use only the files already in the data folder")
    p.add_argument("--debug", action="store_true", help="save the pages received from the portal")
    p.add_argument("--inspect", action="store_true", help="show the first rows of the first file and exit")
    p.add_argument("--demo", action="store_true", help="use synthetic data (no account, no download)")
    p.add_argument("--lstar-source", choices=["file", "igrf", "external"], help="where L / L* comes from")
    p.add_argument("--model", help="external field model for --lstar-source external (T05, T01...)")
    p.add_argument("--mode", choices=["grid", "scatter"], help="plot mode")
    p.add_argument("--bin-s", type=int, help="time averaging of the data [s] (smaller = more L* points, slower)")
    p.add_argument("--l-bin", type=float, help="grid mode: L* bin width")
    p.add_argument("--time-bin-h", type=float, help="grid mode: time bin width [h]")
    p.add_argument("--output", help="output image name")
    p.add_argument("--show", action="store_true", help="open the figure window")
    a, _unknown = p.parse_known_args()      # ignores extra args (Jupyter / VS Code interactive)
    if a.start:
        cfg = replace(cfg, START=datetime.fromisoformat(a.start))
    if a.end:
        end = datetime.fromisoformat(a.end)
        if len(a.end) <= 10:                 # a bare date -> until the end of that day
            end = end + timedelta(days=1) - timedelta(seconds=1)
        cfg = replace(cfg, END=end)
    if a.file:
        cfg = replace(cfg, DATA_FILE=a.file)
    if a.data_dir:
        cfg = replace(cfg, DATA_DIR=a.data_dir)
    if a.no_download:
        cfg = replace(cfg, AUTO_DOWNLOAD=False)
    if a.debug:
        cfg = replace(cfg, DOWNLOAD_DEBUG=True)
    if a.lstar_source:
        cfg = replace(cfg, LSTAR_SOURCE=a.lstar_source)
    if a.model:
        cfg = replace(cfg, EXTERNAL_MODEL=a.model.strip().upper())
    if a.mode:
        cfg = replace(cfg, PLOT_MODE=a.mode)
    if a.bin_s:
        cfg = replace(cfg, BIN_S=a.bin_s)
    if a.l_bin:
        cfg = replace(cfg, L_BIN=a.l_bin)
    if a.time_bin_h:
        cfg = replace(cfg, TIME_BIN_H=a.time_bin_h)
    if a.output:
        cfg = replace(cfg, OUTPUT=a.output)
    if a.show:
        cfg = replace(cfg, SHOW=True)
    return cfg, a


def inspect_file(cfg, path):
    """Print the number of columns and the first row of a file, with column names."""
    df = _read_table(path, nrows=3)
    print(f"{path}: {df.shape[1]} columns (Config.COLUMNS has {len(cfg.COLUMNS)})")
    if df.shape[1] == len(cfg.COLUMNS):
        row = df.iloc[0]
        for c in list(cfg.TIME_COLS) + list(cfg.FLUX_VARS) + [cfg.LAT_VAR, cfg.LON_VAR, cfg.RAD_VAR,
                                                               cfg.FLAG_VAR, "LU", "LI", "Pitch"]:
            print(f"  {c:10s} = {row[list(cfg.COLUMNS).index(c)]}")


def main(cfg=None):
    args = None
    if cfg is None:
        cfg, args = parse_args(Config())
    demo = bool(args and args.demo)

    if demo:                                    # synthetic data: no account, no download
        out_dir = make_demo_files(cfg)
        cfg = replace(cfg, DATA_DIR=str(out_dir), AUTO_DOWNLOAD=False, LSTAR_SOURCE="file",
                      START=None, END=None)
        print(f"Demo files written to {out_dir}/ (synthetic, not physical).")

    files = ensure_data(cfg)
    if args and args.download_only:
        print(f"Done: {len(files)} file(s) in {cfg.DATA_DIR}")
        return None
    if args and args.inspect:
        inspect_file(cfg, files[0])
        return None

    print(f"Reading {len(files)} file(s)...")
    data = select_window(cfg, read_ept_files(cfg, files))
    print(f"{len(data['time'])} samples, {data['time'][0]} -> {data['time'][-1]}")
    binned = bin_samples(data, cfg.BIN_S)
    print(f"{len(binned['time'])} bins of {cfg.BIN_S} s")
    L = get_lstar(cfg, binned)
    print(f"L valid in {np.isfinite(L).sum()} of {len(L)} bins")

    fig = plot_lstar_time(cfg, binned["time"], L, binned["flux"])
    fig.savefig(cfg.OUTPUT, dpi=cfg.DPI)
    print(f"Saved {cfg.OUTPUT}")
    if cfg.SHOW:
        plt.show()
    return fig


if __name__ == "__main__":
    main()