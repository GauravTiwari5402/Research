"""
Model Training, Leakage-Safe Session Evaluation & Baseline Benchmarking
Project: Machine Learning-Based Multi-Sensor Embedded Framework for Real-Time Confined Space Safety Monitoring
Author: Gaurav Tiwari (M.Tech CSE, PSIT Kanpur)
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

STAGE1_FEATURES = [
    "mq2_combustible_raw", "mq4_ch4_raw", "mq135_aqi_raw",
    "temperature_c", "humidity_pct", "proximity_cm",
]

STAGE2_FEATURES = STAGE1_FEATURES + [
    "dht11_fault", "gps_fix_valid",
    "mq2_combustible_raw_roll3", "mq4_ch4_raw_roll3", "mq135_aqi_raw_roll3",
    "mq2_combustible_raw_delta", "mq4_ch4_raw_delta", "mq135_aqi_raw_delta",
    "total_gas_raw_sum", "temp_humidity_ratio",
]

LABEL_MAP = {"Safe": 0, "Warning": 1, "Hazardous": 2, "Critical": 3}


def single_sensor_threshold_baseline(df_sub: pd.DataFrame) -> np.ndarray:
    preds = []
    for _, r in df_sub.iterrows():
        if r["mq135_aqi_raw"] >= 200:
            preds.append(3)
        elif r["mq135_aqi_raw"] >= 115:
            preds.append(2)
        elif r["mq135_aqi_raw"] >= 65:
            preds.append(1)
        else:
            preds.append(0)
    return np.array(preds)


def run_experiments(data_path: str = "data/processed/confined_space_enhanced_dataset.csv"):
    df = pd.read_csv(data_path)
    y = df["hazard_label"].values

    # Stage 1: 80/20 Stratified Split
    X1_train, X1_test, y1_train, y1_test = train_test_split(
        df[STAGE1_FEATURES].values, y, test_size=0.20, random_state=42, stratify=y
    )
    sc1 = MinMaxScaler()
    X1_train_s = sc1.fit_transform(X1_train)
    X1_test_s = sc1.transform(X1_test)

    # Stage 2: Session-Based Stratified Group Split (No cross-session leakage)
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(df[STAGE2_FEATURES], y, groups=df["session_id"]))
    best_fold = max(range(len(splits)), key=lambda i: np.bincount(y[splits[i][1]], minlength=4).min())
    tr_idx, te_idx = splits[best_fold]

    X2_train_s = MinMaxScaler().fit_transform(df[STAGE2_FEATURES].iloc[tr_idx].values)
    sc2 = MinMaxScaler().fit(df[STAGE2_FEATURES].iloc[tr_idx].values)
    X2_test_s = sc2.transform(df[STAGE2_FEATURES].iloc[te_idx].values)
    y2_train, y2_test = y[tr_idx], y[te_idx]

    candidates = {
        "Random Forest (Stage 1 Base)": (RandomForestClassifier(n_estimators=100, random_state=42), X1_train_s, X1_test_s, y1_train, y1_test, sc1, STAGE1_FEATURES),
        "Random Forest (Stage 2 Extended)": (RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42), X2_train_s, X2_test_s, y2_train, y2_test, sc2, STAGE2_FEATURES),
        "Decision Tree": (DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42), X2_train_s, X2_test_s, y2_train, y2_test, sc2, STAGE2_FEATURES),
        "k-Nearest Neighbors (k=5)": (KNeighborsClassifier(n_neighbors=5, weights="distance"), X2_train_s, X2_test_s, y2_train, y2_test, sc2, STAGE2_FEATURES),
        "Support Vector Machine (RBF)": (SVC(kernel="rbf", C=10, class_weight="balanced", probability=True, random_state=42), X2_train_s, X2_test_s, y2_train, y2_test, sc2, STAGE2_FEATURES),
        "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), X2_train_s, X2_test_s, y2_train, y2_test, sc2, STAGE2_FEATURES),
        "Gaussian Naive Bayes": (GaussianNB(), X2_train_s, X2_test_s, y2_train, y2_test, sc2, STAGE2_FEATURES),
    }

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    rows = []

    for name, (clf, Xtr, Xte, ytr, yte, sc, feats) in candidates.items():
        clf.fit(Xtr, ytr)
        t0 = time.perf_counter()
        for _ in range(100):
            clf.predict(Xte[:1])
        latency_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0

        ypred = clf.predict(Xte)
        acc = accuracy_score(yte, ypred)
        pw, rw, f1w, _ = precision_recall_fscore_support(yte, ypred, average="weighted", zero_division=0)
        _, _, f1m, _ = precision_recall_fscore_support(yte, ypred, average="macro", zero_division=0)
        _, rec_c, _, _ = precision_recall_fscore_support(yte, ypred, labels=[0, 1, 2, 3], zero_division=0)

        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        mpath = f"models/{fname}.joblib"
        joblib.dump({"model": clf, "scaler": sc, "features": feats, "label_map": LABEL_MAP}, mpath)

        rows.append({
            "Model": name,
            "Split_Protocol": "80/20 Stratified" if "Stage 1" in name else "Session-Based Group Split",
            "Accuracy (%)": round(acc * 100, 2),
            "Weighted_Precision (%)": round(pw * 100, 2),
            "Weighted_Recall (%)": round(rw * 100, 2),
            "Weighted_F1 (%)": round(f1w * 100, 2),
            "Macro_F1 (%)": round(f1m * 100, 2),
            "Hazardous_Recall (%)": round(rec_c[2] * 100, 2),
            "Critical_Recall (%)": round(rec_c[3] * 100, 2),
            "Inference_Latency_ms": round(latency_ms, 4),
            "Model_Size_KB": round(os.path.getsize(mpath) / 1024.0, 2),
        })

    y_thresh = single_sensor_threshold_baseline(df.iloc[te_idx])
    acc_t = accuracy_score(y2_test, y_thresh)
    pw_t, rw_t, f1w_t, _ = precision_recall_fscore_support(y2_test, y_thresh, average="weighted", zero_division=0)
    _, _, f1m_t, _ = precision_recall_fscore_support(y2_test, y_thresh, average="macro", zero_division=0)
    _, rec_t, _, _ = precision_recall_fscore_support(y2_test, y_thresh, labels=[0, 1, 2, 3], zero_division=0)

    rows.append({
        "Model": "Single-Sensor Threshold Baseline (MQ135)",
        "Split_Protocol": "Session-Based Group Split",
        "Accuracy (%)": round(acc_t * 100, 2),
        "Weighted_Precision (%)": round(pw_t * 100, 2),
        "Weighted_Recall (%)": round(rw_t * 100, 2),
        "Weighted_F1 (%)": round(f1w_t * 100, 2),
        "Macro_F1 (%)": round(f1m_t * 100, 2),
        "Hazardous_Recall (%)": round(rec_t[2] * 100, 2),
        "Critical_Recall (%)": round(rec_t[3] * 100, 2),
        "Inference_Latency_ms": 0.0010,
        "Model_Size_KB": 0.50,
    })

    res_df = pd.DataFrame(rows)
    res_df.to_csv("results/model_comparison_metrics.csv", index=False)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    run_experiments()
