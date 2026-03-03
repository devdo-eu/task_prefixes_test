import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from formatting import load_config

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


CONFIG = load_config()
CHART_CONFIG = CONFIG["chart"]
COLORS = CHART_CONFIG["colors"]
ASYMMETRY = CONFIG["asymmetry_levels"]

BG_COLOR = COLORS["bg"]
PANEL_BG = COLORS["panel_bg"]
TEXT_COLOR = COLORS["text"]
TEXT_SECONDARY = COLORS["text_secondary"]
GRID_COLOR = COLORS["grid"]
GREEN = COLORS["green"]
BLUE = COLORS["blue"]
RED = COLORS["red"]

FIGURE_CONFIG = CHART_CONFIG["figure"]
WIDTH_INCHES = FIGURE_CONFIG["width"] / FIGURE_CONFIG["dpi"]
HEIGHT_INCHES = FIGURE_CONFIG["height"] / FIGURE_CONFIG["dpi"]


def load_results(results_path: Path | None = None) -> dict:
    if results_path is None:
        results_path = Path(__file__).parent / "results.json"
    with open(results_path, encoding="utf-8") as f:
        return json.load(f)


def _calculate_improvement(model_data: dict, task: str, metric: str) -> float:
    correct = model_data[task]["correct_prefix"][metric]
    no_prefix = model_data[task]["no_prefix"][metric]
    return ((correct - no_prefix) / no_prefix) * 100


def _draw_bar_chart(ax: plt.Axes, results: dict) -> None:
    ax.set_facecolor(PANEL_BG)

    tasks = ["Wyszukiwanie", "Klasyfikacja", "STS", "Grupowanie"]
    task_keys = ["retrieval", "classification", "sts", "clustering"]
    metrics = {
        "Wyszukiwanie": "mrr",
        "Klasyfikacja": "accuracy",
        "STS": "spearman",
        "Grupowanie": "v_measure"
    }

    embgemma_improvements = []
    e5_improvements = []

    for task, task_key in zip(tasks, task_keys):
        metric = metrics[task]
        embgemma_improvements.append(_calculate_improvement(results["EmbGemma"], task_key, metric))
        e5_improvements.append(_calculate_improvement(results["E5-large"], task_key, metric))

    x = np.arange(len(tasks))
    width = 0.35

    bars_embgemma = ax.bar(
        x - width/2, embgemma_improvements, width,
        label="EmbGemma", color=GREEN, zorder=3
    )

    bars_e5 = []
    for i, val in enumerate(e5_improvements):
        color = RED if val < 0 else BLUE
        bar = ax.bar(
            x[i] + width/2, val, width,
            color=color, zorder=3
        )
        bars_e5.append(bar)

    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.2, linestyle="-", zorder=2)

    ax.set_ylabel("Zysk z prefiksu (%)", fontsize=13, color=TEXT_COLOR, fontweight="medium")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=12, color=TEXT_COLOR)
    ax.tick_params(axis='y', labelsize=11, colors=TEXT_COLOR)

    asymmetry_labels = {
        "HIGH": "WYSOKA",
        "MEDIUM": "ŚREDNIA",
        "LOW": "NISKA"
    }

    asymmetry_keys = ["Retrieval", "Classification", "STS", "Clustering"]

    for i, asymmetry_key in enumerate(asymmetry_keys):
        asymmetry = ASYMMETRY[asymmetry_key]
        asymmetry_pl = asymmetry_labels.get(asymmetry, asymmetry)
        ax.text(
            i, ax.get_ylim()[0] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.08,
            f"({asymmetry_pl})",
            ha="center", va="top", fontsize=10, color=TEXT_SECONDARY, style="italic"
        )

    for bars, values in [(bars_embgemma, embgemma_improvements), (bars_e5, e5_improvements)]:
        if isinstance(bars, list):
            for bar, val in zip(bars, values):
                height = bar[0].get_height()
                y_pos = height + 0.3 if height > 0 else height - 0.3
                va = "bottom" if height > 0 else "top"
                ax.text(
                    bar[0].get_x() + bar[0].get_width() / 2, y_pos,
                    f"{val:+.1f}%", ha="center", va=va,
                    fontsize=11, color=TEXT_COLOR, fontweight="bold"
                )
        else:
            for bar, val in zip(bars, values):
                height = bar.get_height()
                y_pos = height + 0.3 if height > 0 else height - 0.3
                va = "bottom" if height > 0 else "top"
                ax.text(
                    bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{val:+.1f}%", ha="center", va=va,
                    fontsize=11, color=TEXT_COLOR, fontweight="bold"
                )

    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6, alpha=0.5, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=GREEN, label="EmbGemma"),
        Patch(facecolor=BLUE, label="E5-large")
    ]
    ax.legend(
        handles=legend_elements, loc="upper left",
        fontsize=11, framealpha=0.9, facecolor=PANEL_BG, edgecolor=GRID_COLOR
    )


def _get_cell_color(value: float, row_values: list[float]) -> str:
    max_val = max(row_values)
    min_val = min(row_values)

    if abs(value - max_val) < 1e-6:
        return GREEN
    elif abs(value - min_val) < 1e-6:
        return RED
    else:
        return PANEL_BG


def _draw_retrieval_table(ax: plt.Axes, results: dict) -> None:
    ax.set_facecolor(BG_COLOR)
    ax.axis("off")

    ax.set_title(
        "Wyszukiwanie: porównanie 3 warunków",
        fontsize=14, color=TEXT_COLOR, pad=14,
        fontfamily="sans-serif", fontweight="medium", loc="left"
    )

    metrics = ["MRR", "Recall@10", "NDCG@10"]
    metric_keys = ["mrr", "recall@10", "ndcg@10"]

    col_labels = [
        "Metryka",
        "EmbG\nBrak", "EmbG\nPoprawny", "EmbG\nBłędny",
        "E5\nBrak", "E5\nPoprawny", "E5\nBłędny"
    ]

    cell_text = []
    cell_colors = []

    for metric_name, metric_key in zip(metrics, metric_keys):
        eg_no = results["EmbGemma"]["retrieval"]["no_prefix"][metric_key]
        eg_correct = results["EmbGemma"]["retrieval"]["correct_prefix"][metric_key]
        eg_wrong = results["EmbGemma"]["retrieval"]["wrong_prefix"][metric_key]
        e5_no = results["E5-large"]["retrieval"]["no_prefix"][metric_key]
        e5_correct = results["E5-large"]["retrieval"]["correct_prefix"][metric_key]
        e5_wrong = results["E5-large"]["retrieval"]["wrong_prefix"][metric_key]

        row_text = [
            metric_name,
            f"{eg_no:.3f}", f"{eg_correct:.3f}", f"{eg_wrong:.3f}",
            f"{e5_no:.3f}", f"{e5_correct:.3f}", f"{e5_wrong:.3f}"
        ]
        cell_text.append(row_text)

        eg_values = [eg_no, eg_correct, eg_wrong]
        e5_values = [e5_no, e5_correct, e5_wrong]

        row_colors = [
            PANEL_BG,
            _get_cell_color(eg_no, eg_values),
            _get_cell_color(eg_correct, eg_values),
            _get_cell_color(eg_wrong, eg_values),
            _get_cell_color(e5_no, e5_values),
            _get_cell_color(e5_correct, e5_values),
            _get_cell_color(e5_wrong, e5_values)
        ]
        cell_colors.append(row_colors)

    table = ax.table(
        cellText=cell_text, colLabels=col_labels,
        cellLoc="center", loc="upper center",
        bbox=[0.0, 0.1, 1.0, 0.85]
    )
    table.auto_set_font_size(False)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID_COLOR)
        cell.set_linewidth(1.0)

        if row == 0:
            cell.set_facecolor("#1e2130")
            cell.set_text_props(
                color=TEXT_COLOR, fontsize=11, fontweight="bold", fontfamily="sans-serif"
            )
            cell.set_height(0.18)
        else:
            if col == 0:
                cell.set_facecolor("#1e2130")
                cell.set_text_props(
                    color=TEXT_COLOR, fontsize=12, fontweight="medium", fontfamily="sans-serif"
                )
            else:
                cell.set_facecolor(cell_colors[row - 1][col])
                cell.set_text_props(
                    color=TEXT_COLOR, fontsize=12, fontweight="bold", fontfamily="sans-serif"
                )
            cell.set_height(0.12)


def main(results_path: Path | None = None) -> None:
    if results_path is None:
        results_path = Path(__file__).parent / "results.json"

    if not results_path.exists():
        logger.error(f"Results file not found: {results_path}")
        logger.error("Please run the experiment first to generate results.json")
        return

    results = load_results(results_path)
    logger.info("Loaded results from JSON")

    sns.set_theme(style="dark", rc={
        "axes.facecolor": PANEL_BG, "figure.facecolor": BG_COLOR,
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_COLOR,
        "grid.color": GRID_COLOR, "axes.edgecolor": GRID_COLOR,
    })

    fig = plt.figure(
        figsize=(WIDTH_INCHES, HEIGHT_INCHES),
        dpi=FIGURE_CONFIG["dpi"]
    )
    fig.patch.set_facecolor(BG_COLOR)

    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.2, 1.0], hspace=0.32,
        left=0.12, right=0.95, top=0.86, bottom=0.06
    )

    fig.text(
        0.50, 0.96, "Prefiksy zadaniowe: kiedy naprawdę pomagają?",
        ha="center", va="center", fontsize=20, fontweight="bold",
        color=TEXT_COLOR, fontfamily="sans-serif"
    )
    fig.text(
        0.50, 0.925,
        "Benchmarki PL-MTEB | EmbeddingGemma-300M vs multilingual-e5-large",
        ha="center", va="center", fontsize=11, color=TEXT_SECONDARY, fontfamily="sans-serif"
    )

    _draw_bar_chart(fig.add_subplot(gs[0]), results)
    _draw_retrieval_table(fig.add_subplot(gs[1]), results)

    output_path = Path(__file__).parent / "chart.png"
    fig.savefig(output_path, dpi=FIGURE_CONFIG["dpi"], bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)

    logger.info(f"Chart saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results.json")
    args = parser.parse_args()
    main(Path(__file__).parent / args.results)
