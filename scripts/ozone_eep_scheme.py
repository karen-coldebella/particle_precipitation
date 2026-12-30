#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ozone_eep_scheme.py
===================
Schematic of ozone depletion by energetic electron precipitation (EEP), for the
"NEUTRAL ATMOSPHERE RESPONSES" slide (AGU 2026 talk).

Outputs (in OUTPUT_DIR):
  ozone_eep_chemistry_scheme.pdf / .png   the chemistry scheme (vector PDF: drag into Keynote)
  proposed_sequence_O3.pdf / .png         the "Proposed sequence of events" flowchart,
                                          extended with the atmospheric-chemistry step

Everything is drawn at its real size on the slide (cm), so the font sizes in pt
are the sizes seen in the slide (16:9 slide = 33.87 x 19.05 cm).

Chemistry (see e.g. Rusch et al., 1981; Solomon et al., 1981; Sinnhuber et al., 2012):
  ionization/dissociation of N2 and O2 by the precipitating electrons
  -> HOx (H, OH) via water-cluster ions (~2 HOx per ion pair below ~80 km)
  -> NOx (N, NO) via N(2D), N(4S) + O2 -> NO + O
  -> catalytic O3 loss:  H + O3 -> OH + O2 ; OH + O -> H + O2
                         NO + O3 -> NO2 + O2 ; NO2 + O -> NO + O2
                         net: O3 + O -> 2 O2
Peak energy-deposition altitude of the electrons (approximate): 100 keV ~ 80 km,
500 keV ~ 65 km, 1 MeV ~ 60 km.

Usage:  python ozone_eep_scheme.py [--no-show]
"""

#%%
import argparse
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

#%%
# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = Path("figures")

FONT = "Helvetica Neue"          # the deck uses Calibri (not installed here)
SCHEME_W, SCHEME_H = 11.2, 14.0  # cm
SEQ_W, SEQ_H = 8.4, 9.6          # cm

FS_TITLE = 12.5                  # pt
FS_BODY = 10.5
FS_NOTE = 9.0
FS_REF = 7.5

# colors (light blue / lavender of the deck's boxes)
C_HEAD = "#b9c6e4"
C_LIGHT = "#d8e0ef"
C_TEXT = "#1f2a44"
C_HOX = "#2f5597"
C_NOX = "#c55a11"
C_LOSS_FC = "#f6d5d1"
C_LOSS_EC = "#b22222"
C_ARROW = "#4d4d4d"

REFS = "Rusch et al. (1981); Solomon et al. (1981); Sinnhuber et al. (2012)"

def register_ttc_faces(ttc="/System/Library/Fonts/HelveticaNeue.ttc", faces=(0, 1, 2)):
    """matplotlib only sees the first face of a .ttc: save regular/bold/italic as .ttf."""
    try:
        from fontTools.ttLib import TTCollection
    except ImportError:
        return
    if not Path(ttc).exists():
        return
    out = Path(tempfile.gettempdir()) / "ttc_faces"
    out.mkdir(exist_ok=True)
    coll = TTCollection(ttc)
    for i in faces:
        f = out / f"{Path(ttc).stem}_{i}.ttf"
        if not f.exists():
            coll.fonts[i].save(f)
        fm.fontManager.addfont(str(f))


register_ttc_faces()

plt.rcParams.update({
    "font.family": FONT,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold",
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


#%%
# =============================================================================
# DRAWING HELPERS (all coordinates in cm)
# =============================================================================
def box(ax, x, y, w, h, fc, ec="none", lw=1.2, r=0.25, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def txt(ax, x, y, s, fs=FS_BODY, c=C_TEXT, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=5, **kw)


def arrow(ax, p0, p1, c=C_ARROW, lw=1.6, rad=0.0, ms=12):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0,
                                 zorder=4))


def cycle(ax, cx, cy, a, b, top, bottom, c, dx=1.25, r=0.42):
    """Catalytic cycle: node a (left) <-> node b (right); top arc a->b, bottom arc b->a."""
    for x, s in ((cx - dx, a), (cx + dx, b)):
        ax.add_patch(Circle((x, cy), r, fc="white", ec=c, lw=1.6, zorder=3))
        txt(ax, x, cy, s, fs=FS_BODY, c=c, weight="bold")
    arrow(ax, (cx - dx + 0.25, cy + r * 0.85), (cx + dx - 0.25, cy + r * 0.85), c=c, rad=-0.45)
    arrow(ax, (cx + dx - 0.25, cy - r * 0.85), (cx - dx + 0.25, cy - r * 0.85), c=c, rad=-0.45)
    txt(ax, cx, cy + 1.13, top, fs=FS_NOTE, c=c)
    txt(ax, cx, cy - 1.13, bottom, fs=FS_NOTE, c=c)


#%%
# =============================================================================
# THE CHEMISTRY SCHEME
# =============================================================================
def draw_scheme(ax, x0=0.0, y0=0.0, W=SCHEME_W, H=SCHEME_H):
    X = lambda u: x0 + u * W          # noqa: E731  (relative -> cm)
    Y = lambda v: y0 + v              # cm from the bottom of the scheme
    g = 0.25                          # gap between the two columns (cm)
    cw = (W - g) / 2                  # column width
    xl, xr = X(0), X(0) + cw + g      # left / right column x
    cl, cr = xl + cw / 2, xr + cw / 2

    # 1) precipitation
    yt = H - 1.65
    box(ax, X(0), Y(yt), W, 1.65, C_HEAD)
    txt(ax, X(0.5), Y(yt + 1.15), "Energetic electron precipitation over SAMA",
        fs=FS_TITLE, weight="bold")
    txt(ax, X(0.5), Y(yt + 0.48), r"energy deposited at: 100 keV $\approx$ 80 km  ·  "
                                  r"500 keV $\approx$ 65 km", fs=FS_NOTE)
    arrow(ax, (X(0.5), Y(yt)), (X(0.5), Y(yt - 0.4)))

    # 2) ionization
    yi = yt - 0.4 - 1.6
    box(ax, X(0), Y(yi), W, 1.6, C_LIGHT)
    txt(ax, X(0.5), Y(yi + 1.22), "Ionization and dissociation of N$_2$ and O$_2$",
        fs=FS_TITLE, weight="bold")
    txt(ax, X(0.5), Y(yi + 0.72), r"e$^-$ + N$_2$, O$_2$ $\rightarrow$ N$_2^+$, O$_2^+$ + 2e$^-$")
    txt(ax, X(0.5), Y(yi + 0.28), r"e$^-$ + N$_2$ $\rightarrow$ N + N + e$^-$")
    arrow(ax, (cl, Y(yi)), (cl, Y(yi - 0.4)), c=C_HOX)
    arrow(ax, (cr, Y(yi)), (cr, Y(yi - 0.4)), c=C_NOX)

    # 3) production of HOx / NOx
    yp = yi - 0.4 - 1.6
    for x, c, title, l1, l2 in (
            (xl, C_HOX, r"HO$_x$ production", r"water-cluster ions:",
             r"H$_2$O $\rightarrow$ H + OH"),
            (xr, C_NOX, r"NO$_x$ production", r"N($^2$D), N($^4$S) + O$_2$",
             r"$\rightarrow$ NO + O")):
        box(ax, x, Y(yp), cw, 1.6, "white", ec=c, lw=1.6)
        txt(ax, x + cw / 2, Y(yp + 1.22), title, fs=FS_TITLE, c=c, weight="bold")
        txt(ax, x + cw / 2, Y(yp + 0.74), l1)
        txt(ax, x + cw / 2, Y(yp + 0.3), l2)
        arrow(ax, (x + cw / 2, Y(yp)), (x + cw / 2, Y(yp - 0.4)), c=c)

    # 4) catalytic cycles
    hc = 6.05
    yc = yp - 0.4 - hc
    for x, c, title, a, b, r1, r2, note in (
            (xl, C_HOX, r"HO$_x$ catalytic cycle", "H", "OH",
             r"H + O$_3$ $\rightarrow$ OH + O$_2$", r"OH + O $\rightarrow$ H + O$_2$",
             "short-lived (hours):\nfast, local O$_3$ loss"),
            (xr, C_NOX, r"NO$_x$ catalytic cycle", "NO", "NO$_2$",
             r"NO + O$_3$ $\rightarrow$ NO$_2$ + O$_2$", r"NO$_2$ + O $\rightarrow$ NO + O$_2$",
             "longer-lived (days):\ncan be transported down")):
        box(ax, x, Y(yc), cw, hc, C_LIGHT)
        mx = x + cw / 2
        txt(ax, mx, Y(yc + hc - 0.42), title, fs=FS_TITLE, c=c, weight="bold")
        cycle(ax, mx, Y(yc + hc - 2.05), a, b, r"+ O$_3$  $\rightarrow$  O$_2$",
              r"+ O  $\rightarrow$  O$_2$", c, r=0.46 if len(b) > 3 else 0.42)
        txt(ax, mx, Y(yc + 2.35), r1)
        txt(ax, mx, Y(yc + 1.9), r2)
        ax.plot([x + 0.5, x + cw - 0.5], [Y(yc + 1.62)] * 2, color=c, lw=0.9, zorder=5)
        txt(ax, mx, Y(yc + 1.3), r"net:  O$_3$ + O $\rightarrow$ 2O$_2$", weight="bold")
        txt(ax, mx, Y(yc + 0.55), note, fs=FS_NOTE, style="italic", linespacing=1.15)
        arrow(ax, (mx, Y(yc)), (mx, Y(yc - 0.45)), c=c)

    # 5) ozone loss
    yo = yc - 0.45 - 1.15
    box(ax, X(0), Y(yo), W, 1.15, C_LOSS_FC, ec=C_LOSS_EC, lw=1.6)
    txt(ax, X(0.5), Y(yo + 0.58), r"O$_3$ depletion in the mesosphere (~60–80 km)",
        fs=FS_TITLE, c=C_LOSS_EC, weight="bold")
    txt(ax, X(0.5), Y(yo - 0.32), REFS, fs=FS_REF, c="0.35")


#%%
# =============================================================================
# THE "PROPOSED SEQUENCE OF EVENTS" FLOWCHART
# =============================================================================
SEQ_STEPS = (
    "ICMEs impact and geomagnetic storm",
    "Particle injection and transport",
    "Slot region filling and inner\nradiation belt enhancement",
    "Hiss wave activity and\nwave–particle interaction",
    "Precipitation over SAMA",
    "Ionization, HO$_x$/NO$_x$ production\nand O$_3$ depletion",
)


def draw_sequence(ax, x0=0.0, y0=0.0, W=SEQ_W, H=SEQ_H, title=True):
    n = len(SEQ_STEPS)
    top = H - (0.9 if title else 0.0)
    if title:
        txt(ax, x0 + W / 2, y0 + H - 0.35, "Proposed sequence of events", fs=15)
    ga = 0.38                                    # arrow length
    bh = (top - ga * (n - 1)) / n
    for i, s in enumerate(SEQ_STEPS):
        y = y0 + top - (i + 1) * bh - i * ga
        last = i == n - 1
        box(ax, x0, y, W, bh, C_LOSS_FC if last else C_LIGHT,
            ec=C_LOSS_EC if last else "none", lw=1.6, r=0.2)
        txt(ax, x0 + W / 2, y + bh / 2, s, fs=FS_BODY + 0.5, linespacing=1.15,
            c=C_LOSS_EC if last else C_TEXT, weight="bold" if last else "normal")
        if not last:
            arrow(ax, (x0 + W / 2, y), (x0 + W / 2, y - ga), ms=10, lw=1.3)


#%%
# =============================================================================
# FIGURES
# =============================================================================
def blank(w_cm, h_cm):
    fig = plt.figure(figsize=(w_cm / 2.54, h_cm / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_cm)
    ax.set_ylim(0, h_cm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    for ext in ("pdf", "png"):
        p = OUTPUT_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=300, transparent=True)
        print(f"saved: {p.resolve()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-show", action="store_true")
    a, _ = ap.parse_known_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = blank(SCHEME_W, SCHEME_H + 0.25)
    draw_scheme(ax, y0=0.25)
    save(fig, "ozone_eep_chemistry_scheme")

    fig, ax = blank(SEQ_W, SEQ_H)
    draw_sequence(ax)
    save(fig, "proposed_sequence_O3")

    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
