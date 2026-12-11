"""Evaluate independent Acevedo and published-barcode AML_Hehr protocols."""
import argparse
import ast
import csv
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(name, y, folds, features, standardize, output):
    rows, predictions = [], []
    for fold, (train, test) in enumerate(folds, 1):
        x_train, x_test = features(train, test)
        c = 1.0 if standardize else len(np.unique(y)) * len(train) / 100
        classifier = LogisticRegression(C=c, max_iter=3000, tol=1e-4)
        learner = make_pipeline(StandardScaler(), classifier) if standardize else classifier
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            learner.fit(x_train, y[train])
        prediction = learner.predict(x_test)
        target = y[test]
        rows.append(dict(model=name, fold=fold, train=len(train), test=len(test),
                         accuracy=accuracy_score(target, prediction),
                         weighted_f1=f1_score(target, prediction, average="weighted"),
                         macro_f1=f1_score(target, prediction, average="macro"),
                         balanced_accuracy=balanced_accuracy_score(target, prediction),
                         iterations=int(classifier.n_iter_.max()),
                         converged=not any(issubclass(w.category, ConvergenceWarning) for w in captured)))
        predictions.extend(dict(model=name, fold=fold, row=int(i), label=a, prediction=b)
                           for i, a, b in zip(test, target, prediction))
        print(name, rows[-1], flush=True)
    write_csv(output / f"{name}_predictions.csv", predictions)
    return rows


METRICS = ("accuracy", "weighted_f1", "macro_f1", "balanced_accuracy")


def summarize(rows, output, name):
    result = []
    for model in dict.fromkeys(r["model"] for r in rows):
        selected = [r for r in rows if r["model"] == model]
        for metric in METRICS:
            values = [r[metric] for r in selected]
            result.append(dict(model=model, metric=metric, mean=np.mean(values),
                               sd=np.std(values, ddof=1), samples=sum(r["test"] for r in selected),
                               converged_folds=sum(r["converged"] for r in selected)))
    write_csv(output / f"{name}_summary.csv", result)
    write_csv(output / f"{name}_folds.csv", rows)
    return result


def aml(source, output):
    directory = source / "out/feature_data/sae_8jsxk3co/custom/hehr"
    barcode = np.load(directory / "cls_sae_cnt.npy", allow_pickle=False)
    ids = (source / "configs/classnames/hehr_classnames.txt").read_text().splitlines()
    notebook = json.loads((source / "analysis/patient_analysis.ipynb").read_text())
    statements = (node for cell in notebook["cells"] if cell["cell_type"] == "code"
                  for node in ast.parse("".join(cell["source"])).body)
    mapping = next(ast.literal_eval(node.value) for node in statements if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "disease_patient_dict" for t in node.targets))
    labels = {pid: label for label, members in mapping.items() for pid in members}
    if barcode.shape != (len(ids), 49152) or len(set(ids)) != len(ids):
        raise ValueError("Official barcode rows cannot be matched to patient labels")
    if not np.isfinite(barcode).all():
        raise ValueError("Non-finite published barcode")
    keep = np.array([index for index, pid in enumerate(ids) if pid in labels])
    print(f"Published barcode rows: {len(ids)}; author-labeled rows: {len(keep)}", flush=True)
    barcode = barcode[keep]
    y = np.array([labels[ids[index]] for index in keep])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
    # The public notebook has no Fig. 4 fold list or filter implementation.
    # Use complete published barcodes, preserving their author-provided scale.
    rows = evaluate("official_barcodes", y, folds, lambda tr, te: (barcode[tr], barcode[te]),
                    False, output)
    summary = summarize(rows, output, "aml_hehr")
    value = next(r for r in summary if r["metric"] == "weighted_f1")
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.errorbar([0, 1], [0.832, value["mean"]], yerr=[0.044, value["sd"]],
                fmt="o", capsize=5, color="#234d73")
    ax.set(xticks=[0, 1], xticklabels=["Paper Fig. 4", "Local author-barcode probe"],
           ylabel="Patient-level weighted F1", ylim=(0, 1),
           title="AML_Hehr | different evaluation protocols")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(output / "aml_hehr_fig4_context.png", dpi=170)
    plt.close(fig)


def acevedo(directory, output):
    manifest = json.loads((directory / "manifest.json").read_text())
    entries = manifest["entries"]
    y = np.array([row[-1] for row in entries])
    starts = list(range(0, len(y), manifest["chunk"]))
    files = [directory / f"chunk_{i:06}.npz" for i in starts]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
    for i, path in zip(starts, files):
        with np.load(path) as d:
            if len(d["mse"]) != min(manifest["chunk"], len(y) - i):
                raise ValueError(f"Invalid chunk length: {path}")
    rows = []
    for key in ("raw", "reconstructed"):
        parts = []
        for path in files:
            with np.load(path) as d:
                parts.append(d[key])
        matrix = np.concatenate(parts)
        rows.extend(evaluate(key, y, folds, lambda tr, te: (matrix[tr], matrix[te]), True, output))

    def train_selected_counts(train, test):
        mask = np.zeros(len(y), dtype=bool)
        mask[train] = True
        totals = np.zeros(49152)
        squares = np.zeros_like(totals)
        for start, path in zip(starts, files):
            with np.load(path) as data:
                counts = data["counts"]
                selected = counts[mask[start:start + len(counts)]].astype(np.float32)
                totals += selected.sum(0, dtype=np.float64)
                squares += np.einsum("ij,ij->j", selected, selected, dtype=np.float64)
        variance = squares / len(train) - (totals / len(train)) ** 2
        top = np.argsort(-variance, kind="stable")[:768]
        parts = []
        for path in files:
            with np.load(path) as data:
                parts.append(data["counts"][:, top])
        matrix = np.concatenate(parts)
        return matrix[train], matrix[test]

    rows.extend(evaluate("sae_patch_counts", y, folds, train_selected_counts, True, output))
    result = summarize(rows, output, "acevedo")
    diagnostic = {k: [] for k in ("mse", "l0", "driver_bytes", "seconds")}
    for path in files:
        with np.load(path) as data:
            for key in diagnostic:
                diagnostic[key].append(np.atleast_1d(data[key]))
    diagnostic = {k: np.concatenate(v) for k, v in diagnostic.items()}
    summary = []
    for key, values in (("patch_mse", diagnostic["mse"]), ("positive_latents", diagnostic["l0"]),
                        ("zero_fraction", 1 - diagnostic["l0"] / 49152)):
        summary.append(dict(metric=key, mean=np.mean(values), sd=np.std(values, ddof=1), n=len(y)))
    write_csv(output / "acevedo_reconstruction.csv", summary)
    print("Extraction seconds", diagnostic["seconds"].sum(),
          "maximum sampled driver bytes", diagnostic["driver_bytes"].max(),
          "chunk bytes", sum(p.stat().st_size for p in files), flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for index, model in enumerate(("raw", "reconstructed", "sae_patch_counts")):
        selected = [r for r in result if r["model"] == model]
        ax.bar(np.arange(4) + (index - 1) * .23, [r["mean"] for r in selected],
               yerr=[r["sd"] for r in selected], width=.22, label=model.replace("_", " "), capsize=2)
    ax.set(xticks=range(4), xticklabels=["Accuracy", "Weighted F1", "Macro F1", "Balanced accuracy"],
           ylabel="Mean across five folds", ylim=(0, 1), title="Acevedo | independent cell classification")
    ax.legend(loc="lower right")
    fig.savefig(output / "acevedo_performance.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--official-source", type=Path)
    inputs.add_argument("--acevedo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        if args.official_source:
            aml(args.official_source, args.output)
        else:
            acevedo(args.acevedo, args.output)
