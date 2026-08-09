import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# Production-grade clinical colour palette (colourblind-safe, print-safe)
FINDING_COLOURS = {
    "Mass":               "#C0392B",   # deep red   — high concern
    "Nodule":             "#E67E22",   # amber      — moderate concern
    "Pneumothorax":       "#C0392B",   # deep red
    "Consolidation":      "#E67E22",   # amber
    "Infiltration":       "#D4AC0D",   # gold
    "Effusion":           "#1F618D",   # steel blue — non-urgent but notable
    "Atelectasis":        "#1F618D",   # steel blue
    "Emphysema":          "#117A65",   # teal
    "Fibrosis":           "#117A65",   # teal
    "Pneumonia":          "#E67E22",   # amber
    "Pleural_Thickening": "#1F618D",   # steel blue
    "Cardiomegaly":       "#6C3483",   # purple
    "Hernia":             "#6C3483",   # purple
    "Edema":              "#1F618D",   # steel blue
}
DEFAULT_COLOUR = "#566573"             # slate grey for anything unmapped


def generate_findings_chart(all_findings: list, out_path: str) -> str:
    """
    all_findings: list of (label, score) tuples sorted descending
    out_path: full path to save the PNG
    Returns: out_path
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Take top 5 only
    top5 = all_findings[:5]
    if not top5:
        return None

    labels    = [f[0].replace("_", " ") for f in top5]
    scores    = [round(f[1] * 100, 1) for f in top5]
    colours   = [FINDING_COLOURS.get(f[0], DEFAULT_COLOUR) for f in top5]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, scores, color=colours, height=0.55,
                   edgecolor="white", linewidth=0.8)

    # Value labels inside/outside bars
    for bar, score in zip(bars, scores):
        x_pos = bar.get_width()
        ax.text(
            x_pos + 0.8, bar.get_y() + bar.get_height() / 2,
            f"{score}%",
            va="center", ha="left",
            fontsize=9, fontweight="bold",
            color="#2C3E50"
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, color="#2C3E50")
    ax.set_xlabel("Confidence (%)", fontsize=9, color="#566573")
    ax.set_xlim(0, 115)
    ax.set_title("Top Findings — Chest X-Ray Analysis",
                 fontsize=11, fontweight="bold",
                 color="#2C3E50", pad=10)
    ax.axvline(x=50, color="#BDC3C7", linewidth=0.8, linestyle="--")
    ax.text(50.5, -0.7, "threshold", fontsize=7, color="#BDC3C7")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#BDC3C7")
    ax.spines["left"].set_color("#BDC3C7")
    ax.tick_params(colors="#566573")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
