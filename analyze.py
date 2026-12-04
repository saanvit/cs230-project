import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
methods = ["real", "random", "quality", "synthetic_diversity", "anchored", "anchored_ramp"]
names = ["Real only", "Random", "CLIP quality", "Synthetic diversity", "Real + synthetic diversity", "Diversity + ramp"]
runs = [json.loads(p.read_text()) for p in RESULTS.glob("final-*.json")]
assert len(runs) == 36
rows = []
for shots in (5, 10):
    for method, label in zip(methods, names):
        group = sorted([r for r in runs if r["shots"] == shots and r["method"] == method], key=lambda r: r["seed"])
        assert [r["seed"] for r in group] == [0, 1, 2]
        scores = np.array([r["test"]["accuracy"] for r in group]) * 100
        base = sorted([r for r in runs if r["shots"] == shots and r["method"] == "real"], key=lambda r: r["seed"])
        differences = scores - np.array([r["test"]["accuracy"] for r in base]) * 100
        rows.append(dict(shots=shots, method=method, label=label, mean=scores.mean(),
                         sd=scores.std(ddof=1), paired_gain=differences.mean(),
                         paired_gain_sd=differences.std(ddof=1)))
with (OUT / "summary.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, shots in zip(axes, (5, 10)):
    group = [r for r in rows if r["shots"] == shots]
    ax.bar(range(6), [r["mean"] for r in group], yerr=[r["sd"] for r in group],
           capsize=4, color=["#606e79", "#387b96", "#588f70", "#ac8845", "#876999", "#a85e64"])
    ax.set_xticks(range(6), ["Real", "Random", "Quality", "Syn. div.", "Real+syn.", "Ramp"], rotation=35, ha="right")
    ax.set_title(f"{shots} real images per class")
    ax.set_ylim(0, 22)
axes[0].set_ylabel("Test top-1 accuracy (%)")
fig.tight_layout()
fig.savefig(OUT / "accuracy.pdf")
fig.savefig(OUT / "accuracy.png", dpi=180)
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for method in ("real", "random", "anchored", "anchored_ramp"):
    run = next(r for r in runs if r["shots"] == 5 and r["seed"] == 0 and r["method"] == method)
    for ax, field in zip(axes, ("train_accuracy", "validation_accuracy")):
        ax.plot([h["epoch"] for h in run["history"]], [100*h[field] for h in run["history"]], label=method)
for ax, title in zip(axes, ("Training accuracy", "Validation accuracy")):
    ax.set(title=title, xlabel="Epoch", ylabel="Accuracy (%)")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "curves.pdf")
plt.close(fig)
with (OUT / "per-class.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["shots", "method", "class_id", "test_accuracy_mean"])
    for shots in (5, 10):
        for method in methods:
            group = [r for r in runs if r["shots"] == shots and r["method"] == method]
            for label in range(100):
                values = []
                for run in group:
                    target = np.array(run["test"]["targets"])
                    pred = np.array(run["test"]["predictions"])
                    values.append(float(np.mean(pred[target == label] == label)))
                writer.writerow([shots, method, label, np.mean(values)])
example_classes = (0, 8, 20, 50, 90)
image_paths = [ROOT / "pool" / f"{label*10 + column:04d}.png"
               for label in example_classes for column in range(10)]
if all(path.is_file() for path in image_paths):
    run = next(r for r in runs if r["shots"] == 5 and r["seed"] == 0 and r["method"] == "anchored")
    chosen = set(run["selected"])
    canvas = Image.new("RGB", (10*96, 5*118), "white")
    draw = ImageDraw.Draw(canvas)
    for row, label in enumerate(example_classes):
        for column in range(10):
            index = label*10 + column
            with Image.open(ROOT / "pool" / f"{index:04d}.png") as image:
                canvas.paste(image.resize((92, 92)), (column*96, row*118))
            draw.text((column*96, row*118+94), f"{index}: {'chosen' if index in chosen else 'rejected'}", fill="black")
    canvas.save(OUT / "selection.png")
else:
    print("Skipping selection.png: the example images are not available in pool/.")
print(json.dumps(rows, indent=2))
