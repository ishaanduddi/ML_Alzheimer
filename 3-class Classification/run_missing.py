"""
Re-run only the parts of main.ipynb whose outputs are missing, one step at a time.

Usage (from the project folder):  python run_missing.py <step>

Steps, in order:
  check             list which expected outputs exist / are missing (safe, no training)
  tempoboost        train the missing MFCC+PLP + TempoBoostNet config      (notebook Section 16)
  evaluate          rebuild results/model_results.csv with all 27 configs  (Section 17)
  class-comparison  effect-size + auxiliary boxplot figures                (Section 11)
  pca               PCA 90%/95% retraining of the top-2 models per set     (Section 18)
  plots             confusion matrices, ROC, model comparison, curves      (Section 19)
  report            results/classification_report.md                       (Section 19, ablation cell)
  finalize          copy best models into models/ + model_registry.json    (Section 22)

Only the named configuration is trained: the notebook's "skip if already trained" check needs the
temporary model folders, which finalize_models() deleted, so re-running the notebook training
cells as-is would retrain almost every model.
"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")  # save figures without opening windows

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import pandas as pd  # noqa: E402

import evaluation  # noqa: E402
import feature_analysis  # noqa: E402
import feature_extraction  # noqa: E402
import training  # noqa: E402
import utils  # noqa: E402
from utils import RANDOM_STATE, ProjectPaths  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def find_dataset_dir():
    """The dataset folder next to this script, or else in the repository root one level up."""
    for base in [PROJECT_ROOT, os.path.dirname(PROJECT_ROOT)]:
        candidate = os.path.join(base, utils.DATASET_FOLDER_NAME)
        if os.path.isdir(candidate):
            return candidate
    return None  # ProjectPaths.check_dataset() reports the expected location


def setup(need_device=False):
    paths = ProjectPaths(PROJECT_ROOT, dataset_dir=find_dataset_dir())
    paths.check_dataset()
    paths.create_output_dirs()
    utils.set_seed(RANDOM_STATE)
    device = utils.get_device() if need_device else None
    return paths, device


def load_results(paths):
    return pd.read_csv(paths.model_results_csv)


def load_predictions(paths):
    return pd.read_csv(paths.predictions_csv, dtype={"uid": str})


def step_check():
    paths, _ = setup()
    ev, fa = paths.evaluation_dir, paths.feature_analysis_dir
    expected = {
        "model_results.csv": paths.model_results_csv,
        "classification_report.md": paths.classification_report_md,
        "pca_experiments.csv": paths.pca_experiments_csv,
        "pca_predictions.csv": paths.pca_predictions_csv,
        "class_comparison/": fa / feature_analysis.CLASS_COMPARISON_DIR,
        "pca_experiments/ (figures)": fa / feature_analysis.PCA_EXPERIMENT_DIR,
        "evaluation/confusion_matrices/": ev / "confusion_matrices",
        "evaluation/roc_curves/": ev / "roc_curves",
        "evaluation/model_comparisons/": ev / "model_comparisons",
        "evaluation/training_curves/": ev / "training_curves",
        "models/model_registry.json": paths.model_registry_json,
    }
    for name, path in expected.items():
        ok = path.exists() and (path.is_file() or any(path.iterdir()))
        print(f"  [{'OK' if ok else 'MISSING'}] {name}")
    summary = pd.read_csv(paths.training_summary_csv)
    done = set(zip(summary["feature_set"], summary["model"]))
    missing = [(fs, m) for fs in utils.FEATURE_SETS for m in training.MODEL_NAMES if (fs, m) not in done]
    print(f"  Trained configurations: {len(done)} / {len(utils.FEATURE_SETS) * len(training.MODEL_NAMES)}")
    for fs, m in missing:
        print(f"    MISSING config: {fs} + {m}")


def step_tempoboost():
    paths, device = setup(need_device=True)
    split_table = utils.load_split_table(paths)
    training.run_all_experiments(split_table, paths, device, feature_sets=["MFCC+PLP"],
                                 model_names=["TempoBoostNet"], force_retrain=False)


def step_evaluate():
    paths, _ = setup()
    predictions = load_predictions(paths)
    training_summary = pd.read_csv(paths.training_summary_csv)
    results = evaluation.evaluate_all(predictions, training_summary)
    evaluation.save_model_results(results, paths)
    print(f"{len(results)} configurations in model_results.csv")
    print(results.pivot(index="model", columns="feature_set", values="val_macro_f1").round(4))
    best = evaluation.best_configurations(results, per_feature_set=True, top_k=1)
    print("\nBest per feature set (validation Macro-F1):")
    print(best[["feature_set", "model", "val_macro_f1", "test_macro_f1"]].round(4).to_string(index=False))


def step_class_comparison():
    paths, _ = setup()
    split_table = utils.load_split_table(paths)
    out = feature_analysis.plot_class_comparisons(paths, split_table, paths.feature_analysis_dir)
    print(out["group_summary"].round(3))


def step_pca():
    paths, device = setup(need_device=True)
    split_table = utils.load_split_table(paths)
    results = load_results(paths)
    table = feature_analysis.run_pca_experiments(paths, split_table, results, device, top_k=2)
    feature_analysis.plot_pca_experiment_comparison(table, paths.feature_analysis_dir)
    print(table[["feature_set", "model", "variant", "n_features", "val_macro_f1", "val_roc_auc"]].round(4))


def step_plots():
    paths, _ = setup()
    results, predictions = load_results(paths), load_predictions(paths)
    evaluation.plot_model_comparison(results, paths.evaluation_dir)
    evaluation.plot_confusion_matrices(predictions, paths.evaluation_dir)
    evaluation.plot_roc_curves(predictions, None, paths.evaluation_dir)
    histories = utils.load_json(paths.training_histories_json, default={})
    evaluation.plot_training_curves(histories, paths.evaluation_dir)
    print(f"Figures saved under {paths.evaluation_dir}")


def step_report():
    paths, _ = setup()
    split_table = utils.load_split_table(paths)
    results, predictions = load_results(paths), load_predictions(paths)
    pca_table = pd.read_csv(paths.pca_experiments_csv) if paths.pca_experiments_csv.exists() else None
    if pca_table is None:
        print("NOTE: pca_experiments.csv not found - the report will have no PCA section. Run 'pca' first.")
    extraction_report = feature_extraction.load_extraction_report(paths)
    evaluation.write_classification_report(paths, results, predictions, split_table, extraction_report,
                                           None, pca_table)
    print(f"Saved {paths.classification_report_md}")


def step_finalize():
    paths, _ = setup()
    registry = training.finalize_models(paths, load_results(paths))
    for entry in registry["models"]:
        training.load_model_artifacts(paths.root / entry["model_path"])  # check that it loads
        print(f"{entry['feature_extraction_method']:9s} + {entry['model_name']:22s} roles={entry['roles']} "
              f"val Macro-F1={entry['validation_macro_f1']:.4f} -> {entry['model_path']} (loaded OK)")


STEPS = {
    "check": step_check,
    "tempoboost": step_tempoboost,
    "evaluate": step_evaluate,
    "class-comparison": step_class_comparison,
    "pca": step_pca,
    "plots": step_plots,
    "report": step_report,
    "finalize": step_finalize,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        print(__doc__)
        sys.exit(1)
    STEPS[sys.argv[1]]()
