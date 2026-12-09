"""Nature-style matplotlib theme: Helvetica, NPG palette, clean spines, panel letters.

Apply once (nature_style.apply()) then build figures as usual; call
nature_style.finalize(fig) before saving to strip 'A.'-style title prefixes and
stamp bold lower-case panel letters (a, b, c, …) in the Nature convention.
"""
import re

import matplotlib as mpl
import matplotlib.pyplot as plt

# Nature Publishing Group (ggsci 'npg') palette — the recognisable "Nature" colours
NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
       "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"]

# stable role colours
ENC = {"resnet50": "#8491B4", "phikon2": "#4DBBD5", "uni": "#E64B35"}
CLS = {"POLE": "#00A087", "MMRd": "#3C5488", "p53abn": "#E64B35", "NSMP": "#F39B7F"}
INT_EXT = {"internal": "#3C5488", "external": "#E64B35"}

# formal display names for encoders (axis labels must match the figure legends/text)
ENC_NAME = {"resnet50": "ResNet-50", "phikon2": "Phikon-v2", "uni": "UNI"}

# neutral before/after comparison pair (deliberately NOT an encoder or class colour,
# so a grey/blue contrast never reads as "ResNet-50 vs UNI" or as a subtype)
PAIR = {"marginal": "#9AA0A6", "mondrian": "#1F6FB2"}


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Nimbus Sans", "TeX Gyre Heros", "Arial",
                            "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,          # editable text in vector output
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.titleweight": "regular", "axes.titlepad": 4,
        "axes.linewidth": 0.6, "axes.edgecolor": "#222222",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.0, "lines.markersize": 3,
        "legend.frameon": False, "legend.handlelength": 1.4,
        "axes.prop_cycle": mpl.cycler(color=NPG),
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.grid": False,
    })


_PREFIX = re.compile(r"^[A-Z]\d?\.\s*")


def finalize(fig, letters=True):
    """Strip 'A.'-style title prefixes; stamp bold lower-case panel letters.

    Only axes tagged ax._nat_panel (the subplot grid) are lettered, so colour
    bars and inset axes are skipped automatically.
    """
    def empty(ax):
        return (not ax.has_data() and not ax.get_title()
                and not ax.texts and not ax.images and not ax.patches)
    axes = []
    for a in fig.axes:
        if getattr(a, "_nat_panel", False) and not getattr(a, "_nat_skip", False):
            if empty(a):
                a.axis("off")            # hide leftover blank grid cells
            else:
                axes.append(a)
    for li, ax in enumerate(axes):
        t = ax.get_title()
        if t:
            ax.set_title(_PREFIX.sub("", t), loc="center")
        if letters:
            ax.text(-0.06, 1.06, chr(97 + li), transform=ax.transAxes,
                    fontsize=9, fontweight="bold", va="bottom", ha="right")


def skip_letter(ax):
    ax._nat_skip = True
    return ax
