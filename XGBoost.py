import os
import json
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import shap
import optuna
import xgboost as xgb

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (

    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    cohen_kappa_score,
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc
)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

RESULTS_DIR = (
    f"xgboost_fused_results_{timestamp}"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

train_df = pd.read_csv(
    "Training_set_11390.csv"
)

test_df = pd.read_csv(
    "Test_set_2010.csv"
)

drop_cols = ["SMILES", "Target"]

feature_cols = [

    c for c in train_df.columns
    if c not in drop_cols
]

X_train = train_df[
    feature_cols
].values.astype(np.float32)

y_train = train_df[
    "Target"
].values

X_test = test_df[
    feature_cols
].values.astype(np.float32)

y_test = test_df[
    "Target"
].values

print("\nTrain Shape:", X_train.shape)
print("Test Shape :", X_test.shape)


scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_test = scaler.transform(
    X_test
)

def calculate_metrics(
    y_true,
    probs
):

    preds = (
        probs > 0.5
    ).astype(int)

    metrics = {

        "ROC-AUC":
            roc_auc_score(
                y_true,
                probs
            ),

        "PR-AUC":
            average_precision_score(
                y_true,
                probs
            ),

        "F1":
            f1_score(
                y_true,
                preds
            ),

        "MCC":
            matthews_corrcoef(
                y_true,
                preds
            ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_true,
                preds
            ),

        "Kappa":
            cohen_kappa_score(
                y_true,
                preds
            ),

        "Accuracy":
            accuracy_score(
                y_true,
                preds
            )
    }

    return metrics, preds

# OPTUNA OBJECTIVE

def objective(trial):

    params = {

        "objective":
            "binary:logistic",

        "eval_metric":
            "auc",

        "tree_method":
            "hist",

        "learning_rate":
            trial.suggest_float(
                "learning_rate",
                0.01,
                0.1
            ),

        "max_depth":
            trial.suggest_int(
                "max_depth",
                3,
                10
            ),

        "subsample":
            trial.suggest_float(
                "subsample",
                0.6,
                1.0
            ),

        "colsample_bytree":
            trial.suggest_float(
                "colsample_bytree",
                0.6,
                1.0
            ),

        "gamma":
            trial.suggest_float(
                "gamma",
                0,
                5
            ),

        "min_child_weight":
            trial.suggest_int(
                "min_child_weight",
                1,
                10
            ),

        "n_estimators":
            trial.suggest_int(
                "n_estimators",
                100,
                500
            ),

        "n_jobs": -1
    }

    kf = StratifiedKFold(

        n_splits=5,
        shuffle=True,
        random_state=42
    )

    aucs = []

    for train_idx, val_idx in kf.split(
        X_train,
        y_train
    ):

        X_tr = X_train[train_idx]
        X_val = X_train[val_idx]

        y_tr = y_train[train_idx]
        y_val = y_train[val_idx]

        model = xgb.XGBClassifier(
            **params
        )

        model.fit(
            X_tr,
            y_tr
        )

        probs = model.predict_proba(
            X_val
        )[:,1]

        aucs.append(

            roc_auc_score(
                y_val,
                probs
            )
        )

    return np.mean(aucs)

print("\nRunning Optuna...")

study = optuna.create_study(
    direction="maximize"
)

study.optimize(
    objective,
    n_trials=20
)

best_params = study.best_params

print("\nBest Parameters")
print(best_params)

# SAVE BEST PARAMS

with open(

    os.path.join(
        RESULTS_DIR,
        "best_parameters.json"
    ),

    "w"
) as f:

    json.dump(
        best_params,
        f,
        indent=4
    )

# 5-FOLD CV ON TRAIN SET

kf = StratifiedKFold(

    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_metrics = []

fold = 1

for train_idx, val_idx in kf.split(
    X_train,
    y_train
):

    print(f"\nFold {fold}")

    X_tr = X_train[train_idx]
    X_val = X_train[val_idx]

    y_tr = y_train[train_idx]
    y_val = y_train[val_idx]

    model = xgb.XGBClassifier(
        **best_params
    )

    model.fit(
        X_tr,
        y_tr
    )

    probs = model.predict_proba(
        X_val
    )[:,1]

    metrics, preds = calculate_metrics(
        y_val,
        probs
    )

    print(
        f"ROC-AUC: "
        f"{metrics['ROC-AUC']:.4f}"
    )

    cv_metrics.append(metrics)

    fold += 1

# SAVE CV METRICS

metric_names = list(
    cv_metrics[0].keys()
)

summary = []

print("\n========== CV RESULTS ==========")

for metric in metric_names:

    vals = [

        m[metric]
        for m in cv_metrics
    ]

    mean = np.mean(vals)
    std = np.std(vals)

    print(
        f"{metric}: "
        f"{mean:.4f} ± {std:.4f}"
    )

    summary.append([

        metric,
        mean,
        std
    ])

summary_df = pd.DataFrame(

    summary,

    columns=[
        "Metric",
        "Mean",
        "SD"
    ]
)

summary_df.to_csv(

    os.path.join(
        RESULTS_DIR,
        "cv_metrics.csv"
    ),

    index=False
)

# FINAL MODEL

print("\nTraining Final Model...")

final_model = xgb.XGBClassifier(
    **best_params
)

final_model.fit(
    X_train,
    y_train
)

# TEST SET EVALUATION

test_probs = final_model.predict_proba(
    X_test
)[:,1]

test_metrics, test_preds = calculate_metrics(
    y_test,
    test_probs
)

print("\n========== TEST RESULTS ==========")

for k,v in test_metrics.items():

    print(
        f"{k}: {v:.4f}"
    )

# SAVE TEST METRICS

test_df_metrics = pd.DataFrame({

    "Metric":
        list(test_metrics.keys()),

    "Value":
        list(test_metrics.values())
})

test_df_metrics.to_csv(

    os.path.join(
        RESULTS_DIR,
        "test_metrics.csv"
    ),

    index=False
)

# CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    test_preds
)

cm_df = pd.DataFrame(cm)

cm_df.to_csv(

    os.path.join(
        RESULTS_DIR,
        "confusion_matrix.csv"
    ),

    index=False
)

# ROC CURVE

fpr, tpr, _ = roc_curve(
    y_test,
    test_probs
)

plt.figure(figsize=(6,6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC={test_metrics['ROC-AUC']:.3f}"
)

plt.plot([0,1],[0,1],'--')

plt.xlabel(
    "False Positive Rate",
    fontsize=16
)

plt.ylabel(
    "True Positive Rate",
    fontsize=16
)

#plt.title(
#    "ROC Curve",
#    fontsize=18
#)

plt.legend(fontsize=14)

plt.savefig(

    os.path.join(
        RESULTS_DIR,
        "ROC_Curve.png"
    ),

    dpi=300,
    bbox_inches='tight'
)

plt.close()

precision, recall, _ = precision_recall_curve(
    y_test,
    test_probs
)

pr_auc_curve = auc(
    recall,
    precision
)

plt.figure(figsize=(6,6))

plt.plot(
    recall,
    precision,
    label=f"PR-AUC={pr_auc_curve:.3f}"
)

plt.xlabel(
    "Recall",
    fontsize=16
)

plt.ylabel(
    "Precision",
    fontsize=16
)

#plt.title(
#    "Precision-Recall Curve",
#    fontsize=18
#)

plt.legend(fontsize=14)

plt.savefig(

    os.path.join(
        RESULTS_DIR,
        "PR_Curve.png"
    ),

    dpi=300,
    bbox_inches='tight'
)

plt.close()

# SHAP ANALYSIS

print("\nRunning SHAP...")

explainer = shap.TreeExplainer(
    final_model
)

shap_values = explainer.shap_values(
    X_test[:200]
)

# SUMMARY PLOT

shap.summary_plot(

    shap_values,

    X_test[:200],

    show=False
)

#plt.title(
#    "SHAP Summary Plot",
#    fontsize=18
#)

plt.savefig(

    os.path.join(
        RESULTS_DIR,
        "SHAP_Summary.png"
    ),

    dpi=300,
    bbox_inches='tight'
)

plt.close()

# BAR PLOT

shap.summary_plot(

    shap_values,

    X_test[:200],

    plot_type="bar",

    show=False
)

#plt.title(
#    "SHAP Feature Importance",
#    fontsize=18
#)

plt.savefig(

    os.path.join(
        RESULTS_DIR,
        "SHAP_Bar.png"
    ),

    dpi=300,
    bbox_inches='tight'
)

plt.close()

# =========================================================
# SAVE PREDICTIONS
# =========================================================

pred_df = pd.DataFrame({

    "True_Label": y_test,
    "Probability": test_probs,
    "Prediction": test_preds
})

pred_df.to_csv(

    os.path.join(
        RESULTS_DIR,
        "test_predictions.csv"
    ),

    index=False
)



# =========================================================
# SAVE FINAL LIGHTGBM MODEL
# =========================================================

import joblib

model_path = os.path.join(
    RESULTS_DIR,
    "best_xgboost_model.pkl"
)

joblib.dump(
    final_model,
    model_path
)

print("\nSaved model:")
print(model_path)

# =========================================================
# SAVE STANDARD SCALER
# =========================================================

scaler_path = os.path.join(
    RESULTS_DIR,
    "scaler.pkl"
)

joblib.dump(
    scaler,
    scaler_path
)

print("\nSaved scaler:")
print(scaler_path)


print("\nAll results saved in:")
print(RESULTS_DIR)
