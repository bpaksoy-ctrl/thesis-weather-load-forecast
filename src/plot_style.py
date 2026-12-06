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
