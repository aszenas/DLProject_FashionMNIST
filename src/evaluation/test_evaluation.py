"""Final holdout evaluation of the previously selected SVM and MLP models."""

import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision import transforms

from src.models.dl.mlp import build_mlp
from src.models.ml.svm_inference import BatchedRBFPredictor
from src.preprocessing.dl import build_dataloaders
from src.training.dl import predict_model

CLASS_IDS = list(range(10))
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
RUNS = {"svm": ("SVM-00", "SVM-08"), "mlp": ("MLP-00", "MLP-08")}


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _reference(root, model_name, run_id):
    rows = pd.read_csv(root / f"results/experiments/{model_name}_final_metrics.csv")
    matches = rows.loc[rows.run_id == run_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one selected result for {run_id}.")
    row = matches.iloc[0]
    config = json.loads(
        (root / f"artifacts/{model_name}/{run_id}/config.json").read_text(encoding="utf-8")
    )
    split_hash = file_hash(root / "data/splits.npz")
    if json.loads(row.config_json) != config or row.split_sha256 != split_hash:
        raise ValueError(f"Configuration or split mismatch for {run_id}.")
    return row, config, split_hash


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_predictions(predict, device, repeats):
    """Warm up once, then return predictions and median elapsed seconds."""
    if repeats < 1:
        raise ValueError("At least one timing repeat is required.")
    reference = np.asarray(predict(), dtype=np.int64)
    _synchronize(device)
    times = []
    for _ in range(repeats):
        _synchronize(device)
        start = perf_counter()
        predictions = np.asarray(predict(), dtype=np.int64)
        _synchronize(device)
        times.append(perf_counter() - start)
        np.testing.assert_array_equal(predictions, reference)
    return reference, float(np.median(times))


def _result(
    row,
    config,
    split_hash,
    labels,
    predictions,
    model_path,
    preprocessor_path,
    device,
    backend,
    full_time,
    model_time,
    repeats,
):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.shape != (10_000,) or predictions.shape != labels.shape:
        raise ValueError("Expected one prediction for every official test image.")
    if not np.isin(predictions, CLASS_IDS).all() or not np.isin(labels, CLASS_IDS).all():
        raise ValueError("Invalid class IDs.")
    matrix = confusion_matrix(labels, predictions, labels=CLASS_IDS)
    if matrix.sum() != len(labels):
        raise ValueError("Unexpected confusion matrix total.")
    report = classification_report(
        labels,
        predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    model_bytes = model_path.stat().st_size
    preprocessor_bytes = preprocessor_path.stat().st_size if preprocessor_path is not None else 0
    metrics = {
        "run_id": row.run_id,
        "model_name": row.model_name,
        "model_variant": row.model_variant,
        "split": "test",
        "test_samples": len(labels),
        "split_sha256": split_hash,
        "test_label_sha256": hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest(),
        "seed": config["seed"],
        "val_accuracy": float(row.val_accuracy),
        "val_macro_f1": float(row.val_macro_f1),
        "test_accuracy": accuracy_score(labels, predictions),
        "test_macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "test_macro_precision": precision_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "test_macro_recall": recall_score(labels, predictions, average="macro", zero_division=0),
        "training_time_s": float(row.training_time_s),
        "training_device": str(row.device),
        "training_gpu": str(row.gpu) if str(row.device) == "cuda" else "",
        "training_cpu": str(row.cpu),
        "test_inference_time_s": full_time,
        "test_model_inference_time_s": model_time,
        "test_inference_time_per_sample_ms": full_time / len(labels) * 1000,
        "inference_repeats": repeats,
        "inference_device": device.type,
        "inference_backend": backend,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
        "cpu": platform.processor() or platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "model_size_mib": model_bytes / (1024**2),
        "preprocessor_size_mib": preprocessor_bytes / (1024**2),
        "pipeline_size_mib": (model_bytes + preprocessor_bytes) / (1024**2),
        "checkpoint_sha256": file_hash(model_path),
        "preprocessor_sha256": file_hash(preprocessor_path)
        if preprocessor_path is not None
        else "",
        "config_json": json.dumps(config, sort_keys=True),
    }
    return {
        "metrics": metrics,
        "matrix": matrix,
        "report": report,
        "labels": labels,
        "predictions": predictions,
    }


def evaluate_svm(root, run_id, raw_test, labels, device, repeats=5):
    """Only transform using the original fitted preprocessor; never call fit."""
    row, config, split_hash = _reference(root, "svm", run_id)
    model_path = root / f"artifacts/svm/{run_id}/model.joblib"
    preprocessor_path = root / f"artifacts/svm/{run_id}/preprocessor.joblib"
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    features = preprocessor.transform(raw_test)
    if features.shape[1] != model.n_features_in_:
        raise ValueError(f"Unexpected input feature count for {run_id}.")
    predictor = BatchedRBFPredictor(model, device=device)
    sample = np.random.default_rng(42).choice(len(features), size=128, replace=False)
    np.testing.assert_array_equal(
        predictor.predict(features[sample]), model.predict(features[sample])
    )
    print(
        f"{run_id}: SVC prediction parity verified on 128 test samples ({device.type}).", flush=True
    )
    predictions, model_time = measure_predictions(
        lambda: predictor.predict(features), device, repeats
    )
    full_predictions, full_time = measure_predictions(
        lambda: predictor.predict(preprocessor.transform(raw_test)), device, repeats
    )
    np.testing.assert_array_equal(predictions, full_predictions)
    return _result(
        row,
        config,
        split_hash,
        labels,
        predictions,
        model_path,
        preprocessor_path,
        device,
        "PyTorch FP64 RBF",
        full_time,
        model_time,
        repeats,
    )


def _predict_batches(model, batches, device):
    model.eval()
    with torch.inference_mode():
        return torch.cat(
            [model(inputs.to(device)).argmax(dim=1).cpu() for inputs in batches]
        ).numpy()


def evaluate_mlp(
    root, run_id, train_dataset, test_dataset, train_indices, val_indices, device, repeats=5
):
    """Restore the exact checkpoint and its training-derived normalization."""
    row, config, split_hash = _reference(root, "mlp", run_id)
    model_path = root / f"artifacts/mlp/{run_id}/model.pt"
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != config or checkpoint["split_sha256"] != split_hash:
        raise ValueError(f"Checkpoint mismatch for {run_id}.")
    model = build_mlp(config["hidden_sizes"], config["dropout"], config["num_classes"])
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).eval()
    normalization = checkpoint["normalization"]
    if bool(config["standardize"]) != (normalization is not None):
        raise ValueError(f"Normalization mismatch for {run_id}.")
    transform = transforms.Compose(
        [transforms.ToTensor()]
        + (
            [transforms.Normalize(normalization["mean"], normalization["std"])]
            if normalization is not None
            else []
        )
    )
    loaders = build_dataloaders(
        train_dataset,
        test_dataset,
        train_indices,
        val_indices,
        batch_size=config["batch_size"],
        seed=config["seed"],
    )
    test_loader = loaders["test"]
    test_loader.dataset.transform = transform
    batches = [inputs for inputs, _ in test_loader]
    model_predictions, model_time = measure_predictions(
        lambda: _predict_batches(model, batches, device), device, repeats
    )
    predictions, full_time = measure_predictions(
        lambda: predict_model(model, test_loader, device), device, repeats
    )
    np.testing.assert_array_equal(predictions, model_predictions)
    return _result(
        row,
        config,
        split_hash,
        test_dataset.targets,
        predictions,
        model_path,
        None,
        device,
        "PyTorch MLP",
        full_time,
        model_time,
        repeats,
    )


def export_results(model_name, evaluations, source_root, output_root):
    """Save model-specific CSVs and a baseline/optimized test confusion figure."""
    results = output_root / "results/experiments"
    figures = output_root / f"results/figures/{model_name}"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    metric_rows, report_rows, prediction_frames, matrix_rows = [], [], [], []
    fig, axes = plt.subplots(1, len(evaluations), figsize=(16, 7), squeeze=False)
    for axis, evaluation in zip(axes[0], evaluations, strict=True):
        metrics = evaluation["metrics"]
        run_id, variant = metrics["run_id"], metrics["model_variant"]
        metric_rows.append(metrics)
        for class_id, name in enumerate(CLASS_NAMES):
            report_rows.append(
                {
                    "run_id": run_id,
                    "model_variant": variant,
                    "split": "test",
                    "class_id": class_id,
                    "class": name,
                    **evaluation["report"][name],
                }
            )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "run_id": run_id,
                    "model_variant": variant,
                    "sample_index": np.arange(len(evaluation["labels"])),
                    "y_true": evaluation["labels"],
                    "y_pred": evaluation["predictions"],
                }
            )
        )
        for i in CLASS_IDS:
            for j in CLASS_IDS:
                matrix_rows.append(
                    {
                        "run_id": run_id,
                        "model_variant": variant,
                        "true_class": i,
                        "predicted_class": j,
                        "count": int(evaluation["matrix"][i, j]),
                    }
                )
        ConfusionMatrixDisplay(evaluation["matrix"], display_labels=CLASS_NAMES).plot(
            ax=axis,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=60,
            im_kw={"vmin": 0, "vmax": 1000},
        )
        axis.set_title(f"{run_id} – {variant}\nAccuracy: {metrics['test_accuracy']:.2%}")
    fig.suptitle(f"{model_name.upper()} – Official test-set confusion matrices")
    fig.tight_layout()
    fig.savefig(figures / f"{model_name}_test_confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    # Preserve the original train/validation fields and extend the same selected-run table.
    test_metrics = pd.DataFrame(metric_rows)
    fields = [column for column in test_metrics.columns if column.startswith("test_")]
    timing_fields = {
        "inference_repeats": "test_inference_repeats",
        "inference_device": "test_inference_device",
        "inference_backend": "test_inference_backend",
        "gpu": "test_gpu",
        "cpu": "test_cpu",
        "cpu_logical_cores": "test_cpu_logical_cores",
        "os": "test_os",
        "python_version": "test_python_version",
        "torch_version": "test_torch_version",
        "sklearn_version": "test_sklearn_version",
        "numpy_version": "test_numpy_version",
        "checkpoint_sha256": "test_checkpoint_sha256",
        "preprocessor_sha256": "test_preprocessor_sha256",
        "pipeline_size_mib": "test_pipeline_size_mib",
    }
    additions = test_metrics[["run_id", *fields, *timing_fields]].rename(columns=timing_fields)
    historical = pd.read_csv(
        source_root / f"results/experiments/{model_name}_final_metrics.csv",
        dtype=str,
        keep_default_na=False,
    )
    if set(historical.run_id) != set(additions.run_id) or len(historical) != len(additions):
        raise ValueError(
            "Test results must cover exactly the historical baseline and optimized runs."
        )
    historical = historical.drop(
        columns=[c for c in additions.columns if c != "run_id" and c in historical]
    )
    merged = historical.merge(additions, on="run_id", how="left", validate="one_to_one", sort=False)
    merged.to_csv(results / f"{model_name}_final_metrics.csv", index=False)
    pd.DataFrame(report_rows).to_csv(
        results / f"{model_name}_test_classification_report.csv", index=False
    )
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        results / f"{model_name}_test_predictions.csv", index=False
    )
    pd.DataFrame(matrix_rows).to_csv(
        results / f"{model_name}_test_confusion_matrices.csv", index=False
    )
    return merged
