"""Render CropLens's measured search and seed confirmation without loading a model."""

import argparse
import io
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


HERE = Path(__file__).parent
GREEN = "#25965b"
BLUE = "#3978ac"
GREY = "#a5abb3"


def load_progress(root=HERE):
    def read(name):
        return json.loads((root / "reports" / name).read_text(encoding="utf-8"))

    search = read("condition-search-001.json")
    pilot = read("condition-pilot-001.json")
    aggregate = read("condition-supplement-seeds-001.json")
    runs = [read(entry["name"] + ".json") for entry in aggregate["runs"]]
    assert search["status"] == aggregate["status"] == pilot["status"] == "complete"
    assert search["reference_joint_macro_f1"] == pilot["finetuned"]["joint_macro_f1"]
    selected = [search["reference_joint_macro_f1"]]
    for trial in search["trials"]:
        assert trial["status"] == "complete"
        assert trial["decision"] in {"keep", "discard"}
        promoted = trial["joint_macro_f1"] >= selected[-1] + 0.005
        assert (trial["decision"] == "keep") == promoted
        selected.append(trial["joint_macro_f1"] if promoted else selected[-1])
    assert selected[-1] == search["best"]["joint_macro_f1"]
    assert [run["config"]["seed"] for run in runs] == aggregate["seeds"]
    for run in runs:
        assert run["status"] == "complete" and run["completed_steps"] == 400
        for protocol in ("original", "normalized"):
            before = run["before_protocols"][protocol]["answers"]
            after = run["finetuned_protocols"][protocol]["answers"]
            assert len(before) == len(after) == 280
            assert [(a["sha256"], a["truth"]) for a in before] == [(a["sha256"], a["truth"]) for a in after]
            assert before == runs[0]["before_protocols"][protocol]["answers"]
    for protocol in ("original", "normalized"):
        values = [run["finetuned_protocols"][protocol]["joint_macro_f1"] for run in runs]
        summary = aggregate["aggregate"][protocol]["joint_macro_f1"]
        assert statistics.mean(values) == summary["mean"]
        assert statistics.stdev(values) == summary["sample_sd"]
    return search, pilot, aggregate, runs, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "docs/article/figures/croplens-autoresearch-progress")
    args = parser.parse_args()
    search, pilot, aggregate, runs, selected = load_progress()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": "#303740", "text.color": "#20262e",
                         "svg.fonttype": "none", "svg.hashsalt": "croplens"})
    fig, (ax, seeds_ax) = plt.subplots(1, 2, figsize=(16, 7.8), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.065, right=0.97, top=0.77, bottom=0.31, wspace=0.25)
    fig.suptitle("CropLens Autoresearch Progress", x=0.065, y=0.965, ha="left", fontsize=25, weight="bold")
    fig.text(0.065, 0.895, "Liquid LFM2.5-VL-1.6B  /  language-side LoRA  /  14 crop–condition classes", fontsize=12, color="#59616b")
    fig.text(0.065, 0.850, "Measured development results · 3 search trials + 1 supplemental pilot + 2 seed confirmations", fontsize=11, color="#59616b")
    for axis in (ax, seeds_ax):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e6e9ed", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#9da5ae")
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        axis.set_ylabel("Validation joint macro F1 (higher is better)", labelpad=10)

    trials = search["trials"]
    kept = sum(trial["decision"] == "keep" for trial in trials)
    ax.set_title(f"A   Bounded search: {len(trials)} trials, {kept} kept improvements", loc="left", fontsize=13, pad=17)
    x = list(range(len(trials) + 1))
    observed = [selected[0]] + [trial["joint_macro_f1"] for trial in trials]
    ax.step(x, selected, where="post", color=GREEN, linewidth=2.5, alpha=0.8, zorder=2)
    for index, value in enumerate(observed):
        keep = index == 0 or trials[index - 1]["decision"] == "keep"
        ax.scatter(index, value, s=105 if keep else 85, color=GREEN if keep else GREY,
                   marker="o" if keep else "X", edgecolors="#26342c" if keep else "white", linewidths=0.7, zorder=4)
    annotations = [
        (0, f"Reference: {observed[0]:.4f}\nLR 2e-4 · rank 8", (0.08, 0.883)),
        (1, "Lower LR: 1e-4\nKept · " + f"{observed[1]:.4f}", (0.44, 0.905)),
        (2, "Higher LR: 4e-4\nSelected · " + f"{observed[2]:.4f}", (1.63, 0.880)),
        (3, "Rank 16: " + f"{observed[3]:.4f}" + "\nDiscarded: gain < 0.005", (2.07, 0.912)),
    ]
    for index, label, text in annotations:
        ax.annotate(label, xy=(index, observed[index]), xytext=text, fontsize=10,
                    color=GREEN if index < 3 else "#69717a",
                    arrowprops={"arrowstyle": "-", "color": "#b1b8bf", "lw": 0.8})
    ax.set_xlim(-0.18, 3.48)
    ax.set_ylim(0.871, 0.920)
    ax.set_xticks(x, ["0\nReference", "1\nLR-low", "2\nLR-high", "3\nRank-16"])
    ax.set_xlabel("Search experiment #", labelpad=12)
    ax.legend(handles=[Line2D([], [], color=GREEN, lw=2, label="Selected score (promotion policy)"),
                       Line2D([], [], color=GREY, marker="X", ls="none", label="Discarded trial")],
              loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, fontsize=10)

    seeds_ax.set_title("B   Supplemental training: three-seed confirmation", loc="left", fontsize=13, pad=17)
    for protocol, color, offset, label in (("original", GREEN, -0.075, "Original validation"),
                                           ("normalized", BLUE, 0.075, "Size-normalized validation")):
        values = [run["finetuned_protocols"][protocol]["joint_macro_f1"] for run in runs]
        seeds_ax.scatter([i + offset for i in range(len(runs))], values, s=100, color=color,
                         edgecolors="white", linewidths=0.8, zorder=4, label=label)
        parent = runs[0]["before_protocols"][protocol]["joint_macro_f1"]
        seeds_ax.axhline(parent, color=color, linestyle=(0, (4, 4)), linewidth=1.3, alpha=0.65)
        for i, value in enumerate(values):
            seeds_ax.annotate(f"{value:.4f}", (i + offset, value), xytext=(0, 10),
                              textcoords="offset points", ha="center", fontsize=10, color=color)
    seeds_ax.set_xlim(-0.42, 2.42)
    seeds_ax.set_ylim(0.852, 0.980)
    seeds_ax.set_xticks(range(len(runs)), [f"{run['config']['seed']}" for run in runs])
    seeds_ax.set_xlabel("Training seed · same parent and photos (not sequential trials)", labelpad=12)
    handles, labels = seeds_ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#727b85", ls="--", lw=1.3))
    labels.append("Dashed lines: matched parent scores")
    seeds_ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, fontsize=10)
    original = aggregate["aggregate"]["original"]["joint_macro_f1"]
    normalized = aggregate["aggregate"]["normalized"]["joint_macro_f1"]
    fig.text(0.065, 0.080, f"Untuned base: {pilot['untuned']['joint_macro_f1']:.4f} F1. Search: 700 training photos, 400 steps per trial, 280 validation photos.", fontsize=10, color="#59616b")
    fig.text(0.065, 0.051, f"Supplement: 828 training photos. Three-seed F1 (mean ± sample SD): original {original['mean']:.4f} ± {original['sample_sd']:.4f}; normalized {normalized['mean']:.4f} ± {normalized['sample_sd']:.4f}.", fontsize=10, color="#59616b")
    fig.text(0.065, 0.022, "Development only, not field accuracy. Healthy-sugarcane recall remains unstable. Different panels use different y-axis ranges.", fontsize=10, color="#59616b")
    for suffix in (".png", ".svg"):
        destination = args.output.with_suffix(suffix)
        buffer = io.BytesIO()
        metadata = {"Creator": "CropLens plot_autoresearch.py"}
        if suffix == ".svg":
            metadata["Date"] = None
        fig.savefig(buffer, format=suffix[1:], dpi=180, facecolor="white", metadata=metadata)
        content = buffer.getvalue()
        if suffix == ".svg":
            content = ("\n".join(line.rstrip() for line in content.decode("utf-8").splitlines()) + "\n").encode("utf-8")
        if not destination.exists() or destination.read_bytes() != content:
            destination.write_bytes(content)
        print(destination)
    plt.close(fig)


if __name__ == "__main__":
    main()
