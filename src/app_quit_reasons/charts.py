"""The charts used in the README and the Streamlit page."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#2a78d6"
WEAK_NOTE = "* the classifier is often wrong about this type (F1 below 0.6)"


def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def reasons(table: pd.DataFrame, path: Path) -> None:
    t = table.sort_values("percent")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    error = [t["percent"] - t["low"], t["high"] - t["percent"]]
    ax.barh(t["type"], t["percent"], color=BLUE, height=0.62)
    ax.errorbar(t["percent"], t["type"], xerr=error, fmt="none", ecolor="#3a3a37", lw=1.2)
    ax.set_xlabel("% of 400 labelled low-star reviews (lines show 95% intervals)")
    ax.set_title("What one and two star reviews complain about", loc="left")
    tidy(ax)
    save(fig, path)


def mark_weak(table: pd.DataFrame, weak: set[str]) -> pd.DataFrame:
    """Put a star on types the classifier often gets wrong, so nobody leans on those numbers."""
    return table.rename(columns={name: f"{name} *" for name in weak})


def by_year(table: pd.DataFrame, path: Path) -> None:
    """Small multiples: ten lines on one chart would be unreadable."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 4.8), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, table.columns, strict=True):
        ax.plot(table.index, table[name], color=BLUE, lw=2)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylim(0, 1.05 * table.to_numpy().max())
        ax.set_xticks(range(int(table.index.min()), int(table.index.max()) + 1, 4))
        tidy(ax)
    fig.text(0.99, 0.01, WEAK_NOTE, ha="right", fontsize=8, color="#5a5a55")
    fig.supylabel("% of that year's low-star reviews (classifier)", fontsize=9)
    save(fig, path)


def by_app(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 0.38 * len(table) + 1.8))
    image = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(table)), table.index)
    dark = table.to_numpy().max() * 0.55
    for i, row in enumerate(table.to_numpy()):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > dark else "#20201e")  # fmt: skip
    fig.text(0.01, 0.01, WEAK_NOTE, fontsize=8, color="#5a5a55")
    fig.colorbar(image, label="% of the app's low-star reviews")
    ax.set_title("Complaint types in the 15 apps with most low-star reviews", loc="left")
    save(fig, path)
