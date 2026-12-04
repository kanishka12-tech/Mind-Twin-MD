# 🧠 MindTwin-MD: Multimodal Mental Health Screening & Explainable 2-Week Recovery Tracker

**MindTwin-MD** is an interpretable, non-diagnostic multimodal mental-health risk screening framework and interactive **Streamlit** companion covering seven overlapping psychological states: **Anxiety, Depression, Insomnia, Normal, PTSD, Stress, and Suicidal Risk**.

By fusing natural-language self-expression (`20,000` TF-IDF unigrams/bigrams) with `15` objective sleep-architecture and physical-activity biomarkers (plus cyclical `sin/cos` bedtime angles), MindTwin-MD prevents single-modality blind spots, enforces zero-leakage grouped cross-validation, and pairs transparent risk explanations with calming self-help tools and longitudinal 2-week recovery tracking.

---

## ✨ Key Capabilities
- **25-Question Guided Intake (`questionnaire_engine.py`)**: Five structured sections (*Mood, Worry/Panic/Stress, Sleep Architecture, Trauma/Safety, Habits*) deterministically synthesize clinical narrative text alongside `15` behavioral biomarkers and a `0–100` Composite Risk Index.
- **Zero-Leakage Benchmarking (`StratifiedGroupKFold`)**: Audited `2,100` records (`192` overlapping normalized text groups spanning `897` rows) to enforce zero cross-split text leakage across `1,262` Train / `471` Validation / `367` Test samples.
- **Safety & Reliability Guardrails**:
  - **Confidence Gate (`τ = 0.60`)**: Elevates selective test accuracy to **96.0%** (`55.0%` high-certainty coverage) and routes borderline cases to `2` targeted tie-breaker prompts.
  - **Cross-Source Contradiction Detection**: Compares Text-Only LR against Structured Sensors RF and alerts when verbal self-reports contradict sleep/activity telemetry (`79.1%` agree vs. `69.1%` conflict accuracy).
  - **Local Attribution & Privacy Modes**: Surfaces exact top-6 positive/negative word & biometric weights (`w × z`) and supports **Occupation-Omitted** (`0.6971` Macro-F1) and **Sensors-Only** modes.
- **Interactive Streamlit Companion (`app.py`, `disorder_guide.py`, `ui_theme.py`)**: Disorder-adaptive guidance (`CBT`, `CBT-I`, `EMDR`), guided breathing timers (`4-7-8`, `Box`, `5-4-3-2-1`), `24/7` crisis helpline cards, downloadable `.md` screening reports, and persistent `Week 0` vs. `Week 2` `.json` + `.ics` recovery tracking.

---

## 📊 Benchmark Results (Zero-Leakage Grouped Test Split, n = 367)

| Model | Modality | Val Macro-F1 | Test Macro-F1 | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| **Chiong-inspired SVM** | Text only | 0.4351 | 0.4006 | — |
| **Feng-inspired RF** | 15 Sensors | 0.6205 | 0.6392 | 61.31% |
| **DistilBERT Baseline** | Text only (GPU) | 0.6169 *(0.6303)* | 0.6421 *(0.6521)* | 64.58% |
| **Balanced Structured RF (Ours)** | 15 Sensors | **0.6329** | 0.6660 | 64.03% |
| **Combined TF-IDF + LR (Ours)** | Text + Sensors | 0.6195 | **0.6892** | **71.93%** *(**96.0%** @ τ ≥ 0.60)* |

---

## 📁 Repository Structure
- `app.py` — Main Streamlit interface (25-Question Assessment, Remedies & Calm Space, 2-Week Progress & Baseline, Conditions Guide & Contact Us)
- `questionnaire_engine.py` — 25-question scoring, deterministic narrative synthesis & 15-biomarker derivation
- `disorder_guide.py` — Disorder-specific effects, evidence-informed coping plans & biometric safety flags
- `ui_theme.py` — Adaptive botanical & calming themes (`Fresh Botanical Studio`, `Serene Hope`, `Awareness`, `Mindscape Cloud`) & UI components
- `.streamlit/config.toml` — Streamlit light botanical theme defaults (`#EAF7B2` / `#FFFFFF` / `#13443C` / `#13201E`)
- `combined_full_pipeline.joblib` / `structured_only_pipeline.joblib` / `text_only_pipeline.joblib` — Exported trained pipelines
- `experiment_results.csv` / `model_metadata.json` / `checkins_history.json` — Benchmark logs, metadata & persistent demo tracking
- `paper_figures/` & `ieee_figures/` — Evaluation plots, confusion matrices, and architecture diagrams

---

## 🚀 Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 👥 Authors & Project Mentor
**GLA University, Mathura** *(Department of Computer Engineering & Applications)*  
- **Team**: Aryan Tiwari • Kanishka Goyal • Shrishti Tiwari • Kavya Lamba  
- **Mentor**: **Ms. Chhavi Bajpai**

> ⚠️ **Disclaimer**: MindTwin-MD is strictly an educational, non-diagnostic mental-health risk-screening aid designed to support reflection and early awareness, not replace clinical evaluation or professional care.
