"""Shared setup for the analysis scripts: import path, output dirs, plot style, results store."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "arm6_control"))
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "docs" / "results.json"

BLUE, ORANGE, GREEN, RED, GREY = "#1f4fd1", "#e8833a", "#2a9d5c", "#d1342f", "#8a8f98"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})


def save_results(section: str, data: dict):
    allr = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    allr[section] = data
    RESULTS.write_text(json.dumps(allr, indent=2, default=float))


def savefig(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  figure: docs/figures/{name}")
