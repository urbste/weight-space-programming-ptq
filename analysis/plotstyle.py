"""Shared matplotlib style for the paper figures: Times-like serif text (matches newtx in the LaTeX paper), small
sizes for a 6 in text width, vector PDF output with embedded TrueType fonts, and one colour per method family."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH = 6.0  # inches, \textwidth of paper/main.tex

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "legend.frameon": False, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150,
})

# one colour per method family, used in every figure
C = {
    "fp32": "#6e6e6e",
    "rtn": "#c44e52",
    "simple": "#dd8452",     # data-free textbook recipes: clipping, DFQ, bias correction
    "kb": "#2a9d8f",         # kernel balancing / SQuant in code
    "calib": "#8172b3",      # methods that use calibration data
    "claude": "#1f5fbf",     # Claude models, by hand
    "gpt": "#3a923a",        # GPT models, by hand
    "light": "#d9d9d9",
}


def save(fig, path):
    """Write <path>.pdf (used by the paper) and <path>.svg (for the README/web)."""
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.svg")
    plt.close(fig)
