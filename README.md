# BearingLife AI

**Industrial Bearing Predictive Maintenance, Interactive Digital Twin & Remaining Useful Life (RUL) Prognostics**

BearingLife AI is an end-to-end predictive maintenance platform built on the real **IEEE PHM 2012 PRONOSTIA** run-to-failure bearing dataset. It combines 25.6 kHz vibration signal processing, domain-informed spectral/envelope feature engineering, classical ML ensembles, PyTorch deep learning models, and an interactive Streamlit SCADA control room with a live animated ball-bearing Digital Twin.

---

## Key Capabilities

1. **Interactive Industrial Bearing Digital Twin (`app/simulation.py`, `app/components/bearing_twin.py`)**
   - Real-time HTML5 Canvas cross-section of the **NSK 6804DD** bearing (13 rolling elements, rotating shaft/cage, radial hydraulic load indicator, thermal ring glow, vibration micro-jitter, and progressive raceway/ball defect visualization).
   - Physics-informed 25.6 kHz dual-axis vibration synthesis with selectable operating regimes, wear speed, sensor noise, lifecycle wear scrubbing, and acute spall shock injection.
   - Live Hilbert envelope spectrum with theoretical fault-frequency markers (`BPFO`, `BPFI`, `BSF`, `FTF`) and real-time AI inference.

2. **PRONOSTIA Run-to-Failure Diagnostics & Replay (`app/dashboard.py`)**
   - Replay all **11 unseen `Full_Test_Set` bearings** (`Bearing1_3` – `Bearing3_3`) from healthy operation to failure.
   - Inspect actual vs. AI-predicted Health Index trajectories with ±1σ ensemble spread, multi-axis RMS/kurtosis biomarkers, and maintenance advisories.

3. **Custom Accelerometer Snapshot Analyzer (`app/dashboard.py`)**
   - Upload any PRONOSTIA 6-column CSV (`,` or `;` delimited) or 2-column `(horiz_acc, vert_acc)` CSV, or test one-click with bundled real PRONOSTIA snapshots in `assets/pronostia_sample_snapshots.npz`.

4. **Signal Processing & Hybrid ML/DL Pipeline (`src/`)**
   - **Preprocessing (`src/preprocessing.py`)**: Spike/NaN sanitization, DC removal, zero-phase Butterworth bandpass filtering (20 Hz – 12 kHz), and Hilbert resonance envelope extraction (>1.5 kHz).
   - **Feature Engineering (`src/feature_extraction.py`)**: 113 strictly causal features per snapshot — time-domain impulsiveness (RMS, kurtosis, crest/impulse/shape/clearance factors), FFT spectral moments & band energy ratios, Hilbert envelope `BPFO`/`BPFI`/`BSF`/`FTF` harmonic ratios, cross-axis fusion, and causal EMA/baseline ratios.
   - **Models (`src/model.py`, `src/train.py`)**:
     - `ExtraTreesRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`
     - `BearingTemporalNet` (PyTorch causal 1D-CNN + GRU + Temporal Attention dual-head network)
     - `BearingResMLP` (PyTorch Residual MLP)
     - `ExtraTreesClassifier` + TemporalNet 4-stage degradation classifier (`Healthy`, `Early Degradation`, `Moderate Fault`, `Critical Failure`)

---

## Verified Benchmark Results (IEEE PHM 2012 PRONOSTIA)

Evaluated on **17 run-to-failure bearings (24,889 snapshots @ 25.6 kHz)**:
- **Strict PHM 2012 Split**: Trained on `Learning_set` (6 bearings, 7,534 snapshots), evaluated on completely unseen `Full_Test_Set` (11 bearings, 17,355 snapshots).
- **Ensemble Weights** (calibrated via Leave-One-Bearing-Out CV inside `Learning_set`): `extra_trees` (24.2%), `random_forest` (23.4%), `hist_gbr` (20.9%), `temporal_cnn_gru` (16.0%), `res_mlp` (15.5%).

### Held-Out `Full_Test_Set` Model Comparison (11 Unseen Bearings)

| Model | Health Index MAE (%) | Health Index RMSE (%) | Health Index R² | RUL MAE (sec) |
|---|---:|---:|---:|---:|
| `extra_trees` | **12.85%** | **16.60%** | **0.6698** | **4,504.74** |
| `random_forest` | 15.04% | 18.79% | 0.5769 | 5,028.21 |
| `hybrid_ensemble` | 15.91% | 20.43% | 0.4999 | 5,129.95 |
| `hist_gbr` | 17.35% | 21.62% | 0.4397 | 5,593.41 |
| `res_mlp` | 21.16% | 28.90% | -0.0008 | 5,889.96 |
| `temporal_cnn_gru` | 22.34% | 29.98% | -0.0774 | 6,085.69 |

- **Ensemble 4-Stage Classification (`Full_Test_Set`)**: Accuracy = `44.24%`, Macro F1 = `0.3896`
- **Official Truncated-Test Mean PHM 2012 Score**: `0.0894` (e.g., `Bearing1_3`: `0.7347` with `8.9%` RUL error)
- **5-Fold Bearing-Grouped Cross-Validation (All 17 Bearings, 24,889 snapshots)**:
  - Health Index MAE = **`10.33%`**, Health Index RMSE = **`15.26%`**, Health Index R² = **`0.7208`**
  - 4-Stage Classification Accuracy = **`63.06%`**, Macro F1 = **`0.6082`**

---

## Project Structure

```text
BearingLife-AI/
├── .streamlit/
│   └── config.toml                 # Dark SCADA Streamlit theme & server config
├── app/
│   ├── app.py                      # Main Streamlit application entrypoint
│   ├── simulation.py               # Interactive bearing physics simulator & twin UI
│   ├── dashboard.py                # PRONOSTIA diagnostics, CSV analyzer & benchmarks
│   └── components/
│       ├── bearing_twin.py         # HTML5 Canvas animated NSK 6804DD Digital Twin
│       └── metrics_cards.py        # SCADA KPI cards & stage advisory banners
├── src/
│   ├── data_loader.py              # PRONOSTIA CSV loader (',' and ';' support) & geometry
│   ├── preprocessing.py            # Sanitization, Butterworth filtering & Hilbert envelope
│   ├── feature_extraction.py       # 113-feature time, FFT, fault-freq & causal pipeline
│   ├── model.py                    # ML regressors, PyTorch TemporalNet & ResMLP, RUL estimator
│   ├── train.py                    # LOBO calibration, training, GroupCV & artifact export
│   ├── evaluate.py                 # PHM 2012 scoring, per-bearing metrics & PNG plots
│   └── prediction.py               # Online & batch inference engine
├── notebooks/
│   └── BearingLife_AI_Development.ipynb
├── models/
│   └── model_artifacts/            # Trained compact ML/DL weights & metadata.json
├── results/
│   ├── graphs/                     # Saved evaluation PNG charts
│   └── evaluation/                 # Verified JSON/CSV metrics & test trajectories
├── assets/
│   └── pronostia_sample_snapshots.npz
├── tests/
│   └── test_pipeline.py            # Unit & trained-model integration tests
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Local Setup & Execution

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Saim-Patel/BearingLife-AI.git
cd BearingLife-AI
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Streamlit Application

Pre-trained PRONOSTIA model artifacts and evaluation outputs are included in `models/model_artifacts/` and `results/`, so the app launches immediately without downloading the 1.5 GB raw dataset:

```bash
streamlit run app/app.py
```

### 3. Run Tests

```bash
pytest tests/test_pipeline.py -v
```

### 4. (Optional) Retrain from Raw PRONOSTIA Dataset

To reproduce full feature extraction and training from scratch, place the PRONOSTIA dataset under `data/pronostia/` (containing `Learning_set/` and `Full_Test_Set/`) and run:

```bash
python src/train.py --data-dir data/pronostia
```

---

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub (`Saim-Patel/BearingLife-AI`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select repository `Saim-Patel/BearingLife-AI`, branch `main`, and **Main file path**: `app/app.py`.
4. Click **Deploy**. Streamlit Community Cloud automatically installs `requirements.txt` and uses `.streamlit/config.toml`.

---

## Acknowledgments & License

- **Dataset**: FEMTO-ST Institute (Besançon, France) — PRONOSTIA Experimental Platform, IEEE PHM 2012 Prognostic Challenge (*P. Nectoux et al., IEEE ICPHM 2012*).
- **License**: MIT License — see [LICENSE](LICENSE).
