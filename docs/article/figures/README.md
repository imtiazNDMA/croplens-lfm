# CropLens autoresearch figure

![Measured CropLens autoresearch and three-seed confirmation](croplens-autoresearch-progress.png)

Exports: [PNG](croplens-autoresearch-progress.png) (2880 × 1404) and [editable SVG](croplens-autoresearch-progress.svg).

Reproduce from the project root using the existing WSL environment:

```bash
"$HOME/croplens-venv/bin/python" plot_autoresearch.py
```

The script reads stored JSON reports and checks completed statuses, the search promotion path, matched validation identities/baselines and seed aggregate statistics before plotting. It does not load a model, train, or rescore the final test.

- **Panel A:** the recorded three-trial condition search, plus its fine-tuned reference. Two trials were kept. The green step is the selected score under the promotion policy, not the numerical running maximum: rank 16 scored 0.9006 but did not clear the 0.005 promotion margin over the selected 0.8998. The untuned base's 0.2311 F1 is given as context below the plot.
- **Panel B:** the supplemental pilot and two additional continued-training seeds, all from the same frozen parent and using the same photos. Original and normalized scores are separate; dashed lines are their matched parent baselines. The points are replications, not successive search improvements.
- Both panels report joint macro F1 over 14 classes on 280 development-validation photos. Their y-axis ranges differ. Supplemental training uses 828 photos rather than the search's 700; the panels should not be interpreted as a controlled data-only ablation.
- Three-seed original F1: 0.9444 ± 0.0222; normalized: 0.8940 ± 0.0176 (mean ± sample SD). The repeated photos do not become independent new data across seeds. The 32-image healthy-only supplemental set is excluded from this 14-class plot.
- Development scores are not field accuracy. Healthy-sugarcane recall remains unstable; no release promotion is implied.

Sources: `reports/condition-pilot-001.json`, `reports/condition-search-001.json`, the three `condition-supplement*` raw reports and `reports/condition-supplement-seeds-001.json`. Detailed interpretation: [seed confirmation](../../seed-confirmation.md).
