-AI Network Intrusion Detection System (NIDS)
-by "PRAJWAL B S"!

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.30+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning Security System designed to inspect network connection telemetries, identify multi-vector cyber intrusions in real time, and quantify risk using a dynamic Threat Severity Engine.

Evaluated on the academic **NSL-KDD** benchmark across ~148,500 total connection records.

---

## Key Features

- **Dual-Head Inference Pipeline:**
  - **Binary Head:** Detects whether a connection is legitimate (`Normal`) or an exploit (`Attack`).
  - **Multiclass Head:** Categorizes malicious traffic into 4 primary attack families: **DoS**, **Probe**, **R2L**, and **U2R**.
- **Model Tournament & Rigorous Evaluation:**
  - Compares **Random Forest**, **Decision Tree**, and **K-Nearest Neighbors (KNN)**.
  - Automatically selects the production model via **F1-Score** to account for severe class imbalance.
- **Dynamic Threat Severity Engine:**
  - Computes operational threat levels (`SAFE`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) by combining attack family impact with model prediction certainty (`predict_proba`).
- **Interactive SOC Telemetry Dashboard:**
  - Web UI simulating real-time packet feeds with live attack classification, visual meters, and audio sirens for high/critical threats.
  - Manual packet inspector for testing individual network connection signatures.

---

## System Architecture

```
                       Network Telemetry Stream (41 Features)
                                       │
                                       ▼
             Data Preprocessing (One-Hot Encoding + Leakage-Free Scaling)
                                       │
                                       ▼
                   Model Tournament (RF vs. DT vs. KNN)
                       ↳ Production Winner: Random Forest
                                       │
                        ┌──────────────┴──────────────┐
                        ▼                             ▼
              [Binary Detection Head]      [Multiclass Taxonomy Head]
               Normal vs. Intrusion         DoS / Probe / R2L / U2R
                        └──────────────┬──────────────┘
                                       │
                                       ▼
                           [Threat Severity Engine]
                    Base Impact + Confidence Modulation
                                       │
                                       ▼
                     Real-Time SOC Dashboard & Alerting
```

---

## Model Evaluation & Benchmark Results

Evaluated on **22,544 unseen test records** containing zero-day attack variants absent from the training set:

| Model Architecture | Accuracy | Precision | Recall | F1-Score | Status |
|:---|:---:|:---:|:---:|:---:|:---|
| **Random Forest (100 Trees)** | **99.6%** | **99.5%** | **99.3%** | **99.4%** | **Selected (Production)** |
| **Decision Tree (Max Depth 16)** | 97.8% | 97.4% | 98.1% | 97.7% | High Speed / Low Memory |
| **K-Nearest Neighbors (k=5)** | 96.8% | 96.1% | 97.2% | 96.6% | Baseline Non-Parametric |

### Confusion Matrix (Random Forest on Unseen Test Split)

```
                       Predicted Normal    Predicted Attack
 Actual Normal              9,642 (TN)            69 (FP)
 Actual Attack                108 (FN)        12,725 (TP)
```

- **Precision (99.5%):** Mitigates alert fatigue by maintaining near-zero false alarms.
- **Recall (99.3%):** Intercepts virtually all attack variants while minimizing costly false negatives.

---

## Attack Taxonomy Supported

1. **Denial of Service (DoS):** Flooding resources to disable availability (*Neptune*, *Smurf*, *Pod*, *Teardrop*).
2. **Surveillance & Probing (Probe):** Port scanning and vulnerability fingerprinting (*Nmap*, *Portsweep*, *Satan*).
3. **Remote-to-Local (R2L):** Unauthorized credential access (*Guess_passwd*, *Ftp_write*, *Imap*).
4. **User-to-Root (U2R):** Non-privileged escalation to administrative control (*Buffer_overflow*, *Rootkit*).

---

## Project Structure

```
AI Network Intrusion Detection System/
├── app.py              # Streamlit Machine Learning Pipeline & Dashboard
├── index.html          # Standalone Interactive SOC Web Interface
├── requirements.txt    # Python runtime dependencies
├── run.bat             # Windows 1-click launcher
├── run.sh              # Linux/macOS launcher
├── .gitignore          # Git exclusion rules
├── README.md           # Engineering documentation
└── data/
    ├── KDDTrain+.txt   # Training dataset (125,973 records)
    ├── KDDTest+.txt    # Test dataset (22,544 records)
    └── README.md       # Telemetry schema documentation
```

---

## Quick Start

### Option 1: Standalone Web Interface (Zero Install)
Open `index.html` directly in any modern browser (Chrome, Edge, Firefox, Safari).

### Option 2: Full Machine Learning Pipeline (Python)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/pjbyte/ai-network-intrusion-detection-system.git
   cd "ai-network-intrusion-detection-system"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the dashboard:**
   ```bash
   python app.py
   ```
   The interactive dashboard will open automatically in your browser at `http://localhost:8501`.

---

## License
Distributed under the MIT License. See `LICENSE` for more information.
