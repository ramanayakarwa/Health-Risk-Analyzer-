"""Rebuild all three pipelines, evaluation data and training log."""
import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models"
SEED = 42
FILES = {"heart": "heart_cleveland_upload.csv", "diabetes": "Dataset of Diabetes .csv",
         "stroke": "healthcare-dataset-stroke-data.csv"}
CATS = {"heart": "sex cp fbs restecg exang slope ca thal", "diabetes": "Gender",
        "stroke": "gender hypertension heart_disease ever_married work_type Residence_type smoking_status"}


def dataset(key):
    df = pd.read_csv(ROOT / "data" / FILES[key])
    if key == "diabetes":
        df["Gender"] = df.Gender.str.strip().str.upper()
        df["CLASS"] = df.CLASS.str.strip().str.upper().map({"Y": 1, "N": 0})
        df = df.dropna(subset=["CLASS"]).drop_duplicates("No_Pation").drop(columns=["ID", "No_Pation"])
    elif key == "stroke":
        df = df.drop_duplicates("id").drop(columns="id")
    target = {"heart": "condition", "diabetes": "CLASS", "stroke": "stroke"}[key]
    df = df.drop_duplicates(subset=df.columns.drop(target)).reset_index(drop=True)
    y = df.pop(target).astype(int)
    return train_test_split(df, y, stratify=y, test_size=0.2, random_state=SEED)


def pipeline(key, columns):
    cats = CATS[key].split()
    nums = [c for c in columns if c not in cats]
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    prepare = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
        ("num", numeric, nums)])
    indices = list(range(len(cats)))
    encode = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), indices)],
                               remainder="passthrough")
    return Pipeline([("prepare", prepare), ("balance", SMOTENC(categorical_features=indices,
                     random_state=SEED)), ("encode", encode),
                     ("forest", RandomForestClassifier(n_estimators=100, random_state=SEED))])


def evaluate(model, x, y):
    scores = model.predict_proba(x)[:, 1]
    predictions = model.predict(x)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, average="binary", zero_division=0)
    fpr, tpr, _ = roc_curve(y, scores)
    return dict(test_size=len(y), positives=int(y.sum()), accuracy=accuracy_score(y, predictions),
                balanced_accuracy=balanced_accuracy_score(y, predictions), precision=precision,
                recall=recall, f1=f1, roc_auc=roc_auc_score(y, scores),
                average_precision=average_precision_score(y, scores),
                confusion=confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
                fpr=fpr.tolist(), tpr=tpr.tolist())


def train(key):
    x, test, y, truth = dataset(key)
    search = GridSearchCV(pipeline(key, x.columns),
                          {"forest__max_depth": [5, 10], "forest__min_samples_leaf": [2, 5]},
                          scoring="average_precision", n_jobs=3, error_score="raise",
                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
    search.fit(x, y)
    model = search.best_estimator_
    metrics = evaluate(model, test, truth)
    metrics.update(train_size=len(x), params=search.best_params_, features=list(x.columns))
    perm = permutation_importance(model, test, truth, n_repeats=5,
                                  scoring="roc_auc", random_state=SEED)
    pd.DataFrame({"Feature": x.columns, "Importance": perm.importances_mean,
                  "Std": perm.importances_std}).sort_values("Importance", ascending=False).to_csv(
                      OUT / f"{key}_feature_importance.csv", index=False)
    joblib.dump(model, OUT / f"{key}_rf_model.pkl", compress=("xz", 3))
    (OUT / f"{key}_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    with sqlite3.connect(OUT / "model_results.db") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS training_logs (
            disease TEXT, model_type TEXT, accuracy REAL, n_features INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        db.execute("INSERT INTO training_logs(disease,model_type,accuracy,n_features) VALUES (?,?,?,?)",
                   (key.title(), "RF_SMOTENC_fold_v2", metrics["accuracy"], len(x.columns)))
    print(key, metrics["accuracy"], metrics["confusion"], metrics["roc_auc"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in FILES:
        train(name)
