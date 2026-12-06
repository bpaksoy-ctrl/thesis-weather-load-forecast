"""Shared figure styling: one categorical order, recessive grid, thin marks."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed categorical order (validated default palette); colour follows the entity, never its rank.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
GREY, INK, MUTED = "#8a8982", "#0b0b0b", "#52514e"
SURFACE = "#fcfcfb"
SET_COLOR = {"A": BLUE, "B": YELLOW, "C": AQUA, "D": ORANGE}
FAMILY_COLOR = {"Weekly naive": GREY, "SARIMA/SARIMAX": VIOLET, "Linear Regression": BLUE, "Polynomial LR": AQUA, "Random Forest": GREEN, "XGBoost": ORANGE}


def apply():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 220, "savefig.bbox": "tight", "font.size": 9, "font.family": "DejaVu Sans",
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8, "lines.markersize": 4.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


# Thesis figures (V2.8): drawn at about the text width of the thesis (14.6 cm), so that 8-9 pt text stays 8-9 pt in print,
# with panels stacked rather than side by side and no figure titles (the caption carries the description).
W = 6.2


def apply_thesis():
    apply()
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "lines.linewidth": 1.5, "lines.markersize": 4,
    })
