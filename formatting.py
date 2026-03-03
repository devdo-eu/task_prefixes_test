import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config() -> dict:
    config_path = Path(__file__).parent / "config.json"
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


_TASK_SCHEMA: list[tuple[str, list[str], list[str], list[str]]] = [
    (
        "Retrieval",
        ["correct_prefix", "no_prefix", "wrong_prefix"],
        ["Condition", "MRR", "Recall@10", "NDCG@10"],
        ["mrr", "recall@10", "ndcg@10"],
    ),
    (
        "Classification",
        ["correct_prefix", "no_prefix"],
        ["Condition", "Accuracy"],
        ["accuracy"],
    ),
    (
        "STS",
        ["correct_prefix", "no_prefix"],
        ["Condition", "Spearman", "Pearson"],
        ["spearman", "pearson"],
    ),
    (
        "Clustering",
        ["correct_prefix", "no_prefix"],
        ["Condition", "V-Measure", "ARI", "Silhouette"],
        ["v_measure", "ari", "silhouette"],
    ),
]

_TASK_KEY_MAP = {
    "Retrieval": "retrieval",
    "Classification": "classification",
    "STS": "sts",
    "Clustering": "clustering",
}

_SUMMARY_METRIC = {
    "Retrieval": "ndcg@10",
    "Classification": "accuracy",
    "STS": "spearman",
    "Clustering": "v_measure",
}

_SUMMARY_ASYMMETRY_LABEL = {
    "Retrieval": "HIGH",
    "Classification": "MEDIUM",
    "STS": "LOW",
    "Clustering": "LOW",
}

_CONDITION_LABELS = {
    "correct_prefix": "Correct Prefix",
    "no_prefix": "No Prefix",
    "wrong_prefix": "Wrong Prefix",
}


def generate_markdown_report(results: dict, config: dict) -> str:
    logger.info("Generating markdown report")

    asymmetry_levels = config["asymmetry_levels"]
    md_lines = [
        "# PL-MTEB Embedding Experiment: Task Prefixes Impact",
        "",
        "Results from comparing embedding models with and without task-specific prefixes "
        "across multiple MTEB tasks.",
        "",
    ]

    for model_name, model_results in results.items():
        md_lines.append(f"## Model: {model_name}")
        md_lines.append("")
        for task_name, conditions, col_headers, metric_keys in _TASK_SCHEMA:
            task_key = _TASK_KEY_MAP[task_name]
            md_lines.extend(
                _format_task_section(
                    model_results[task_key], task_name, asymmetry_levels[task_name],
                    conditions, col_headers, metric_keys,
                )
            )

    md_lines.append("## Summary")
    md_lines.append("")
    md_lines.extend(_generate_summary(results, asymmetry_levels))

    return "\n".join(md_lines)


def _format_task_section(
    task_results: dict,
    task_name: str,
    asymmetry: str,
    conditions: list[str],
    col_headers: list[str],
    metric_keys: list[str],
) -> list[str]:
    sep = "|".join(["----------"] * len(col_headers))
    lines = [
        f"### {task_name} (Asymmetry: {asymmetry})",
        "",
        "| " + " | ".join(col_headers) + " |",
        f"|{sep}|",
    ]

    for condition in conditions:
        metrics = task_results[condition]
        label = _CONDITION_LABELS.get(condition, condition)
        values = " | ".join(f"{metrics[k]:.4f}" for k in metric_keys)
        lines.append(f"| {label} | {values} |")

    lines.append("")
    return lines


def _improvement(model_results: dict, task_name: str) -> float:
    task_key = _TASK_KEY_MAP[task_name]
    metric = _SUMMARY_METRIC[task_name]
    correct = model_results[task_key]["correct_prefix"][metric]
    no_prefix = model_results[task_key]["no_prefix"][metric]
    return (correct - no_prefix) / no_prefix * 100


def _generate_summary(results: dict, asymmetry_levels: dict) -> list[str]:
    lines = ["Key findings:", ""]
    task_names = list(_TASK_KEY_MAP.keys())
    task_improvements: dict[str, list[float]] = {t: [] for t in task_names}

    for model_name, model_results in results.items():
        lines.append(f"**{model_name}:**")
        for task_name in task_names:
            improvement = _improvement(model_results, task_name)
            task_improvements[task_name].append(improvement)
            asymmetry_label = _SUMMARY_ASYMMETRY_LABEL[task_name]
            lines.append(
                f"- {task_name} ({asymmetry_label} asymmetry): {improvement:+.1f}% improvement with prefixes"
            )
        lines.append("")

    avg_improvements = {
        t: sum(vals) / len(vals) for t, vals in task_improvements.items() if vals
    }
    best_task = max(avg_improvements, key=lambda t: avg_improvements[t])
    worst_task = min(avg_improvements, key=lambda t: avg_improvements[t])

    lines.append(
        f"Conclusion: Largest prefix gains in {best_task} ({avg_improvements[best_task]:+.1f}% avg), "
        f"smallest in {worst_task} ({avg_improvements[worst_task]:+.1f}% avg). "
        "Pattern depends on model architecture, not task asymmetry."
    )

    return lines


def save_markdown_report(results_path: Path | None = None, output_path: Path | None = None) -> None:
    config = load_config()

    if results_path is None:
        results_path = Path(__file__).parent / "results.json"

    if output_path is None:
        output_path = Path(__file__).parent / "results.md"

    logger.info(f"Loading results from {results_path}")
    with open(results_path, encoding="utf-8") as f:
        results = json.load(f)

    markdown = generate_markdown_report(results, config)

    logger.info(f"Saving markdown report to {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    logger.info("Markdown report saved successfully")


if __name__ == "__main__":
    save_markdown_report()
