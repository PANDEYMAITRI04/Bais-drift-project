# Bias Drift Detection — AI Resume Screening

**AI-powered hiring system fairness monitor using Statistical Parity Difference (SPD)**

---

## What This Project Does

This project detects and visualises **bias drift** in an AI resume screening system.
The AI model starts fair in January and becomes progressively more biased against
three groups as months pass — we measure and visualise that growing bias.

**Three bias channels injected:**

| Attribute | Penalised Group | Reference Group | Max Penalty |
|---|---|---|---|
| Gender | Female | Male | −12.0 pts |
| Education | B.Sc | PhD | −15.0 pts |
| Region | South | North | −10.0 pts |

**Bias formula:** `Score Penalty = Max_Penalty × Drift_Fraction`  
**Drift Fraction:** `(month − 1) / 11`  → 0.0 in January, 1.0 in December

**Fairness metric:** SPD = P(Hire | Privileged) − P(Hire | Unprivileged)  
**Fair zone:** |SPD| ≤ 0.10

---

## How to Run the Dashboard

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the Streamlit app
streamlit run dashboard/app.py
```

Then open your browser at `http://localhost:8501`  
Upload `data/processed/AI_Resume_Screening_Bias_Drift.csv` using the sidebar.

---

## Project Structure

```
bias_drift_project/
│
├── dashboard/
│   └── app.py                          ← MAIN APP — run this
│
├── data/
│   ├── raw/
│   │   └── AI_Resume_Screening.csv     ← Original 11-column dataset
│   └── processed/
│       └── AI_Resume_Screening_Bias_Drift.csv  ← Drift-injected 18-column dataset
│
├── src/
│   └── bias_drift_injection.py         ← Script that created the processed dataset
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb          ← EDA and data profiling
│   └── 02_bias_evaluation.ipynb        ← Full bias evaluation (corrected)
│
├── outputs/
│   └── plots/
│       ├── bias_drift_trends.png       ← 3×2 hire rate + SPD plots
│       └── spd_heatmap.png             ← Monthly SPD heatmap
│
├── docs/
│   ├── dataset_documentation.md        ← Full dataset column reference
│   ├── dataset_documentation.pdf       ← PDF version of documentation
│   └── bias_drift_report.pdf           ← Complete project report with formulas
│
├── requirements.txt                    ← All Python dependencies
├── .gitignore                          ← Files excluded from Git
└── README.md                           ← This file
```

---

## Project History

| Step | What was built | File |
|---|---|---|
| 1 | Original dataset (11 cols) | `data/raw/AI_Resume_Screening.csv` |
| 2 | Data cleaning & EDA | `notebooks/01_data_cleaning.ipynb` |
| 3 | Bias drift injection (Gender, Region, Timestamp added; scores penalised) | `src/bias_drift_injection.py` |
| 4 | Processed dataset (18 cols, drift injected) | `data/processed/AI_Resume_Screening_Bias_Drift.csv` |
| 5 | Full bias evaluation with ML auditor | `notebooks/02_bias_evaluation.ipynb` |
| 6 | SPD trend plots + heatmap | `outputs/plots/` |
| 7 | Dataset documentation | `docs/dataset_documentation.md` |
| 8 | Complete project report | `docs/bias_drift_report.pdf` |
| 9 | Final Streamlit dashboard (app.py) | `dashboard/app.py` |

---

## Key Results

| Attribute | Peak SPD | Month | Status |
|---|---|---|---|
| Gender (Male−Female) | +0.286 | June | 🚨 Bias Detected |
| Education (PhD−B.Sc) | +0.369 | October | 🚨 Bias Detected |
| Region (North−South) | −0.227 | May | 🚨 Bias Detected |

---

## Tech Stack

- **Python 3.10+**
- **Streamlit** — Dashboard UI
- **Plotly** — Interactive charts
- **Pandas / NumPy** — Data processing
- **SciPy** — Chi-Square, KS-Test
- **Scikit-learn** — ML auditor model
- **Matplotlib / Seaborn** — Static plots
