"""
AI-Powered Network Intrusion Detection System (NIDS)

An end-to-end machine learning security pipeline evaluated on the NSL-KDD benchmark.
Features multi-model benchmarking (Random Forest, Decision Tree, KNN),
dual-head detection (binary attack classification & multi-class taxonomy),
dynamic threat severity scoring, and a real-time SOC traffic simulator.
"""

import os
import sys
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

# Ensure UTF-8 output across environments
if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
KNN_SAMPLE = 20_000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_FILE = os.path.join(DATA_DIR, "KDDTrain+.txt")
TEST_FILE = os.path.join(DATA_DIR, "KDDTest+.txt")

DOWNLOAD_URLS = [
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/",
]

# NSL-KDD 41 network features + label + difficulty score
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]
FEATURE_COLUMNS = [c for c in COLUMN_NAMES if c not in ("label", "difficulty")]

# Attack taxonomy mapping to primary MITRE/KDD categories
ATTACK_CATEGORY = {
    "normal": "normal",
    # Denial of Service (DoS)
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS", "worm": "DoS",
    # Network Probe / Reconnaissance
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # Remote to Local (R2L) Unauthorized Access
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L",
    # User to Root (U2R) Privilege Escalation
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}

# ---------------------------------------------------------------------------
# Threat Severity Engine
# ---------------------------------------------------------------------------
SEVERITY_LEVELS = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
BASE_SEVERITY = {
    "normal": "SAFE",
    "Probe": "LOW",
    "DoS": "HIGH",
    "R2L": "CRITICAL",
    "U2R": "CRITICAL",
}


def assess_threat(category: str, confidence: float) -> str:
    """Calculates operational threat level from attack taxonomy and prediction certainty."""
    if category == "normal":
        return "SAFE"
    base = BASE_SEVERITY.get(category, "MEDIUM")
    rank = SEVERITY_LEVELS.index(base)
    if confidence >= 0.90:
        rank = min(rank + 1, len(SEVERITY_LEVELS) - 1)
    elif confidence < 0.60:
        rank = max(rank - 1, 1)
    return SEVERITY_LEVELS[rank]


# ---------------------------------------------------------------------------
# Data Ingestion & Pipeline Preprocessing
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading NSL-KDD benchmark dataset...")
def load_data():
    def get_dataset(filename, path):
        if os.path.exists(path) and os.path.getsize(path) > 100_000:
            return
        os.makedirs(DATA_DIR, exist_ok=True)
        temp_path = path + ".tmp"
        headers = {"User-Agent": "Mozilla/5.0"}

        for base_url in DOWNLOAD_URLS:
            try:
                full_url = base_url + quote(filename)
                req = Request(full_url, headers=headers)
                with urlopen(req, timeout=45) as resp, open(temp_path, "wb") as f_out:
                    f_out.write(resp.read())

                if os.path.exists(temp_path) and os.path.getsize(temp_path) > 100_000:
                    if os.path.exists(path):
                        os.remove(path)
                    os.rename(temp_path, path)
                    return
            except Exception:
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                continue

        raise RuntimeError(
            f"Could not load {filename}. Verify internet connection or place file in: {DATA_DIR}")

    get_dataset("KDDTrain+.txt", TRAIN_FILE)
    get_dataset("KDDTest+.txt", TEST_FILE)

    train_df = pd.read_csv(TRAIN_FILE, names=COLUMN_NAMES)
    test_df = pd.read_csv(TEST_FILE, names=COLUMN_NAMES)
    for df in (train_df, test_df):
        df["attack_category"] = df["label"].map(ATTACK_CATEGORY).fillna("unknown")
    return train_df, test_df


def preprocess(train_df, test_df):
    """
    Encodes categorical features and applies standardization.
    StandardScaler is strictly fit on train data to prevent data leakage.
    """
    X_train = pd.get_dummies(train_df[FEATURE_COLUMNS])
    X_test = pd.get_dummies(test_df[FEATURE_COLUMNS])
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    feature_names = X_train.columns.tolist()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, feature_names


# ---------------------------------------------------------------------------
# Model Architecture & Metrics
# ---------------------------------------------------------------------------
def build_models():
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=16,
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100,
                                                max_depth=20,
                                                n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }


def fit_model(model, X, y, subsample=None):
    if subsample and len(X) > subsample:
        idx = np.random.RandomState(RANDOM_STATE).choice(
            len(X), size=subsample, replace=False)
        model.fit(X[idx], y[idx])
    else:
        model.fit(X, y)
    return model


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
CAT_COLORS = {
    "normal": "#10b981",
    "DoS": "#ef4444",
    "Probe": "#06b6d4",
    "R2L": "#8b5cf6",
    "U2R": "#f59e0b",
    "unknown": "#3b82f6",
}


def fig_category_distribution(df):
    counts = df["attack_category"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(counts.index, counts.values,
                  color=[CAT_COLORS.get(k, "#3b82f6") for k in counts.index])
    for b in bars:
        ax.annotate(f"{int(b.get_height()):,}",
                    (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9)
    max_val = max(counts.values) if len(counts) > 0 else 1
    ax.set_ylim(0, max_val * 1.15)
    ax.set_title("Traffic Distribution by Attack Category")
    ax.set_ylabel("Records")
    fig.tight_layout()
    return fig


def fig_model_comparison(results, best_name):
    names = list(results)
    metrics = ["accuracy", "precision", "recall", "f1"]
    width, xs = 0.2, np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(metrics):
        ax.bar(xs + i * width, [results[n][m] for n in names], width, label=m.capitalize())
    ax.set_xticks(xs + 1.5 * width, labels=names)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Model Benchmark Evaluation — Best Performer: {best_name} (F1-score)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def fig_confusion_matrix(cm, model_name):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Normal", "Attack"])
    ax.set_yticks([0, 1], labels=["Normal", "Attack"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    thr = cm.max() / 2 if cm.size > 0 else 0
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", fontsize=12,
                    color="white" if cm[r, c] > thr else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def fig_feature_importance(feature_names, importances, top_n=15):
    importances = np.asarray(importances)
    feature_names = np.asarray(feature_names)
    order = np.argsort(importances)[::-1][:top_n]
    names = [str(feature_names[i]) for i in order][::-1]
    values = importances[order][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names, values, color="#0284c7")
    ax.set_title(f"Top {top_n} Discriminative Network Features (Random Forest)")
    ax.set_xlabel("Feature Importance Gini Score")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Application Pages & Workflow
# ---------------------------------------------------------------------------
def _in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx as g
    except ImportError:
        try:
            from streamlit.scriptrunner import get_script_run_ctx as g
        except ImportError:
            return False
    return g() is not None


def require_state():
    if "state" not in st.session_state:
        st.warning("Models are not trained yet. Navigate to 'Model Benchmark' and click 'Train Models'.")
        st.stop()
    return st.session_state["state"]


def page_overview():
    st.title("🛡️ AI Network Intrusion Detection System")
    st.markdown(
        "An automated machine-learning intrusion detection system (NIDS) designed to classify "
        "network connection telemetries and identify unauthorized attacks in real time."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stack", "Python / Scikit-Learn")
    c2.metric("Dataset", "NSL-KDD Benchmark")
    c3.metric("Models", "RF / DT / KNN")
    c4.metric("Engine", "Severity Scoring")

    st.subheader("System Architecture Pipeline")
    pipeline_text = (
        "Network Telemetry Logs (41 Features)\n"
        "       │\n"
        "       ▼\n"
        "Feature Engineering: One-Hot Encoding + Standardization (fit on train split)\n"
        "       │\n"
        "       ▼\n"
        "Model Tournament: Decision Tree vs. Random Forest vs. KNN\n"
        "       │\n"
        "       ▼\n"
        "Dual-Head Evaluation:\n"
        "  ├─ Head 1 (Binary): Normal Traffic vs. Intrusion\n"
        "  └─ Head 2 (Multiclass): Attack Taxonomy (DoS / Probe / R2L / U2R)\n"
        "       │\n"
        "       ▼\n"
        "Threat Severity Engine: Base Category + Confidence Modulation\n"
        "       │\n"
        "       ▼\n"
        "Live SOC Replay: Real-Time Stream Simulator & Alert Dispatcher"
    )
    st.code(pipeline_text, language="text")

    st.subheader("Architectural Design Principles")
    st.markdown(
        "- **Data Leakage Safeguard:** Feature scaling is computed solely on the training split before transforming the test split.\n"
        "- **Class Imbalance Handling:** Model selection prioritizes F1-Score over raw accuracy to prevent majority-class bias.\n"
        "- **Generalization Testing:** Evaluated against unseen test partitions containing zero-day attack variants absent from training data."
    )


def page_dataset():
    st.title("📊 Dataset Architecture & Telemetry")
    try:
        train_df, test_df = load_data()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Training Records", f"{len(train_df):,}")
    c2.metric("Test Records", f"{len(test_df):,}")
    c3.metric("Network Features", len(FEATURE_COLUMNS))

    fig = fig_category_distribution(train_df)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Attack Taxonomy Reference"):
        st.markdown(
            "| Attack Family | Attack Vector | Benchmark Examples |\n"
            "|:---|:---|:---|\n"
            "| **DoS** | Resource exhaustion / bandwidth flooding | Neptune, Smurf, Pod, Teardrop |\n"
            "| **Probe** | Port scanning / network topology mapping | Nmap, Portsweep, Satan, Ipsweep |\n"
            "| **R2L** | Unauthorized remote access exploitation | Guess_passwd, Ftp_write, Imap |\n"
            "| **U2R** | Local user privilege escalation to root | Buffer_overflow, Loadmodule, Rootkit |"
        )

    with st.expander("Telemetry Preview"):
        st.dataframe(train_df.drop(columns=["difficulty"]).head(10), width="stretch")


def page_train():
    st.title("🤖 Model Benchmark & Tournament")
    st.markdown(
        "Trains and evaluates Decision Tree, Random Forest, and K-Nearest Neighbors on the normalized benchmark. "
        "The winning architecture is selected using F1-score."
    )

    if st.button("🚀 Train Models", type="primary"):
        try:
            p = st.progress(0, text="Loading dataset...")
            train_df, test_df = load_data()
            p.progress(15, text="Transforming features...")
            X_train, X_test, feature_names = preprocess(train_df, test_df)

            y_train = (train_df["label"] != "normal").astype(int).values
            y_test = (test_df["label"] != "normal").astype(int).values
            le = LabelEncoder()
            y_train_cat = le.fit_transform(train_df["attack_category"])
            y_test_cat = le.transform(test_df["attack_category"])

            models, results = {}, {}
            plans = [("Decision Tree", 25, 45), ("Random Forest", 45, 70), ("KNN", 70, 88)]
            for name, lo, hi in plans:
                p.progress(lo, text=f"Training {name}...")
                subsample = KNN_SAMPLE if name == "KNN" else None
                model = fit_model(build_models()[name], X_train, y_train, subsample)
                y_pred = model.predict(X_test)
                results[name] = compute_metrics(y_test, y_pred)
                models[name] = model

            p.progress(90, text="Fitting multiclass category classifier...")
            best_name = max(results, key=lambda n: results[n]["f1"])
            cat_model = fit_model(build_models()[best_name],
                                  X_train, y_train_cat,
                                  KNN_SAMPLE if best_name == "KNN" else None)

            p.progress(97, text="Evaluating against test split...")
            best_pred = models[best_name].predict(X_test)
            cm = confusion_matrix(y_test, best_pred)
            cat_pred = cat_model.predict(X_test)
            cat_report = pd.DataFrame(classification_report(
                y_test_cat, cat_pred, target_names=list(le.classes_),
                output_dict=True, zero_division=0)).T.round(3)

            p.progress(100, text="Complete")
            st.session_state["state"] = {
                "results": results, "models": models, "best_name": best_name,
                "category_model": cat_model, "le": le,
                "X_test": X_test, "y_test": y_test, "test_df": test_df,
                "feature_names": feature_names, "cm": cm,
                "cat_report": cat_report, "y_pred_best": best_pred,
            }
            st.success(f"Benchmark finished — Winning Architecture: **{best_name}**")
        except Exception as e:
            st.error(f"Execution failure: {e}")

    if "state" in st.session_state:
        s = st.session_state["state"]
        st.subheader(f"Evaluation Metrics (Selected: {s['best_name']})")
        res_df = pd.DataFrame(s["results"]).T.round(4)
        st.dataframe(res_df, width="stretch")
        fig = fig_model_comparison(s["results"], s["best_name"])
        st.pyplot(fig)
        plt.close(fig)


def page_results():
    st.title("📈 Performance Analysis & Confusion Matrix")
    s = require_state()

    m = s["results"][s["best_name"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.4f}")
    c2.metric("Precision", f"{m['precision']:.4f}")
    c3.metric("Recall", f"{m['recall']:.4f}")
    c4.metric("F1-Score", f"{m['f1']:.4f}")

    st.subheader(f"Confusion Matrix ({s['best_name']})")
    fig = fig_confusion_matrix(s["cm"], s["best_name"])
    st.pyplot(fig)
    plt.close(fig)
    tn, fp, fn, tp = s["cm"].ravel()
    st.markdown(
        f"**True Negatives (Allowed):** {tn:,} · **False Positives (False Alarms):** {fp:,} · "
        f"**False Negatives (Missed):** {fn:,} · **True Positives (Intercepted):** {tp:,}"
    )

    st.subheader("Multiclass Classification Report")
    st.dataframe(s["cat_report"], width="stretch")


SEV_STYLE = {
    "SAFE": "#10b981",
    "LOW": "#06b6d4",
    "MEDIUM": "#f59e0b",
    "HIGH": "#f97316",
    "CRITICAL": "#ef4444",
}


def page_monitor():
    st.title("🚨 Real-Time SOC Telemetry Stream")
    s = require_state()

    c1, c2, c3 = st.columns([1, 1, 1])
    n_events = c1.slider("Replay Window Size", 10, 60, 30)
    delay = c2.slider("Packet Interval (s)", 0.05, 1.0, 0.20)
    start = c3.button("▶ Start Stream", type="primary")

    with st.expander("Manual Packet Inspector"):
        idx = st.slider("Record Index", 0, len(s["X_test"]) - 1, 0)
        if st.button("Inspect Packet"):
            rec = s["X_test"][idx: idx + 1]
            conf = s["models"][s["best_name"]].predict_proba(rec)[0][1]
            is_attack = conf >= 0.5
            true_label = s["test_df"].iloc[idx]["label"]
            if is_attack:
                pred_cat = s["le"].inverse_transform(s["category_model"].predict(rec))[0]
                cat = pred_cat if pred_cat != "normal" else "Unknown Attack"
                sev = assess_threat(cat if cat in BASE_SEVERITY else "DoS", conf)
                st.error(f"🚨 **INTRUSION DETECTED** — Family: **{cat}** · Confidence: **{conf:.1%}** · Severity: **{sev}** · Signature: `{true_label}`")
            else:
                st.success(f"✅ **NORMAL TRAFFIC** (Attack Probability: {conf:.1%}) · Signature: `{true_label}`")
            st.dataframe(s["test_df"].drop(columns=["difficulty"]).iloc[[idx]].T, width="stretch")

    if not start:
        return

    rng = np.random.RandomState(7)
    idxs = rng.choice(len(s["X_test"]), size=min(n_events, len(s["X_test"])), replace=False)
    model = s["models"][s["best_name"]]

    m1, m2, m3 = st.columns(3)
    box_m1, box_m2, box_m3 = m1.empty(), m2.empty(), m3.empty()
    feed = st.empty()
    lines, alerts, safe, missed = [], 0, 0, 0

    for n, idx in enumerate(idxs, start=1):
        rec = s["X_test"][idx: idx + 1]
        conf = model.predict_proba(rec)[0][1]
        true_label = s["test_df"].iloc[idx]["label"]

        if conf < 0.5:
            safe += 1
            extra = ""
            if true_label != "normal":
                missed += 1
                extra = f' <span style="color:#f59e0b">⚠️ Missed: <b>{true_label}</b></span>'
            lines.append(f'<div style="font-family:monospace;padding:3px 8px;border-left:3px solid #10b981;margin:2px 0;">'
                         f'<b>#{n:03d}</b> [PASS] Normal Connection{extra}</div>')
        else:
            alerts += 1
            pred_cat = s["le"].inverse_transform(s["category_model"].predict(rec))[0]
            cat = pred_cat if pred_cat != "normal" else "Anomaly"
            sev = assess_threat(cat if cat in BASE_SEVERITY else "DoS", conf)
            color = SEV_STYLE.get(sev, "#ef4444")
            lines.append(f'<div style="font-family:monospace;padding:3px 8px;border-left:3px solid {color};margin:2px 0;">'
                         f'<b>#{n:03d}</b> 🚨 <span style="color:{color};font-weight:700">{sev}</span> — {cat} Attack · '
                         f'Conf: {conf:.1%} · Target: <code>{true_label}</code></div>')

        box_m1.metric("Alerts", alerts)
        box_m2.metric("Safe Traffic", safe)
        box_m3.metric("False Negatives", missed)
        feed.markdown("".join(lines[-25:]), unsafe_allow_html=True)
        time.sleep(delay)

    st.success(f"Stream finished — {alerts} alerts intercepted, {safe} normal sessions verified.")


def page_importance():
    st.title("🔍 Feature Importance & Signal Attribution")
    s = require_state()
    top_n = st.slider("Top Features to Display", 5, 30, 15)
    fig = fig_feature_importance(s["feature_names"],
                                 s["models"]["Random Forest"].feature_importances_,
                                 top_n)
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Router & Main Entrypoint
# ---------------------------------------------------------------------------
PAGES = {
    "Overview": page_overview,
    "Dataset Explorer": page_dataset,
    "Model Benchmark": page_train,
    "Results & Metrics": page_results,
    "Live SOC Monitor": page_monitor,
    "Feature Importance": page_importance,
}

if _in_streamlit():
    st.set_page_config(page_title="AI Network Intrusion Detection System", page_icon="🛡️", layout="wide")
    st.sidebar.title("🛡️ AI Network IDS")
    st.sidebar.caption("NSL-KDD Security Pipeline")
    choice = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("Machine Learning Intrusion Detection Framework")
    PAGES[choice]()
elif __name__ == "__main__":
    banner = "=" * 60
    print(banner)
    print("  AI NETWORK INTRUSION DETECTION SYSTEM")
    print("  Starting dashboard on http://localhost:8501")
    print(banner)
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
    sys.exit(stcli.main())
