"""
=============================================================================
  SYNTHETIC BIAS DRIFT INJECTION — AI Resume Screening Dataset
=============================================================================
  Author  : Research Pipeline | Bias Drift Detection Project
  Dataset : AI_Resume_Screening.csv  (1 000 records, 11 columns)
  Purpose : Add synthetic demographics (Gender, Region) + temporal
            Timestamps, then inject gradual, detectable bias drift across
            three sensitive attributes — Education, Gender, Region — so
            that month-wise fairness metrics (SPD, Chi-Square) can reveal
            drift patterns suitable for academic / research demonstration.
=============================================================================

METHODOLOGY SUMMARY  (suitable for inclusion in an academic project report)
----------------------------------------------------------------------------
Real-world algorithmic bias often emerges gradually rather than as a sudden
step-change.  Recruiting AI systems trained on historical data may begin
encoding latent societal biases that worsen over time as feedback loops
reinforce initial decisions.  To study such drift without violating privacy
or relying on unavailable longitudinal data, synthetic bias drift injection
is a well-established research technique (see Friedler et al., 2019;
Barocas & Hardt, 2023).

Three changes are made to the original dataset:

1. Synthetic Demographics  —  Gender (Male/Female) and Region
   (North/South/East/West) are assigned probabilistically, anchored to
   realistic workforce participation rates.  No ground-truth demographic
   labels exist in the source data, so synthetic assignment is the only
   viable path.  Name-based heuristics are intentionally avoided because
   they introduce additional error; pure probabilistic assignment is
   transparent and reproducible.

2. Temporal Timestamps  —  Records are distributed across 12 calendar
   months (Jan–Dec 2024) with a realistic non-uniform monthly volume that
   mimics peak hiring cycles (Q1 ramp-up, mid-year plateau, year-end
   slowdown).  Timestamps enable time-windowed fairness analysis, which
   is the standard evaluation protocol for drift detection.

3. Progressive Bias Drift  —  Three drift scenarios are injected, each
   ramping up linearly from month 1 to month 12:

     a. Gender drift    – Female candidates receive a mild but growing
                          penalty on AI Score and Hire probability,
                          simulating a feedback loop where a model trained
                          on male-dominated historical hires progressively
                          amplifies that disparity.

     b. Education drift – Candidates with B.Sc qualifications are
                          increasingly penalised, representing credential
                          inflation bias where a model up-weights
                          postgraduate degrees over time.

     c. Region drift    – South-region candidates receive worsening
                          outcomes, emulating geographic proxy bias that
                          can arise from location-correlated hiring data.

   Drift is implemented as a month-indexed penalty multiplied by the
   month fraction (month_idx / 11), so the effect is zero in month 1
   and reaches its maximum in month 12.  AI Scores are clipped to
   [0, 100] after adjustment.  Recruiter Decision is re-sampled from a
   Bernoulli distribution whose hire-probability is derived from the
   adjusted AI Score, preserving the realistic score→decision link
   while embedding the drift signal.

Detectability: Statistical Parity Difference (SPD) and Chi-Square tests
applied month-by-month will surface the injected patterns.  The gradual
ramp ensures early months appear near-fair, while later months show
significant disparity — exactly the signature targeted by concept-drift
detection algorithms (e.g., ADWIN, Page-Hinkley, DDM).
"""

# ─────────────────────────── Imports ────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings("ignore")

# Reproducibility
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# ─────────────────────────── 1. Load Dataset ────────────────────────────────
print("=" * 70)
print("  BIAS DRIFT INJECTION — AI Resume Screening Dataset")
print("=" * 70)

df_raw = pd.read_csv("AI_Resume_Screening.csv")
df = df_raw.copy()
N = len(df)
print(f"\n[INFO] Loaded {N} records with columns: {df.columns.tolist()}\n")

# ─────────────────────────── 2. Timestamp Generation ───────────────────────
"""
TIMESTAMP GENERATION LOGIC
---------------------------
We span 12 calendar months (Jan–Dec 2024) to give one full year of
hiring activity.  Hiring volume is NOT flat; it follows a realistic
seasonal pattern observed in tech / knowledge-economy recruiting:

  * Jan–Mar : Ramp-up (post-budget releases, new headcount approvals)
  * Apr–Jun : Mid-year plateau
  * Jul–Sep : Slight dip (summer slowdown + budget reviews)
  * Oct–Dec : Modest year-end push but tapers in Dec (holiday freeze)

Monthly weights are normalised to sum to N, then a random day within
each month is sampled uniformly to produce day-level granularity.
"""

MONTHS_2024 = pd.date_range("2024-01-01", periods=12, freq="MS")  # Month-Start dates

# Realistic, non-uniform monthly hiring volumes (relative weights)
monthly_weights = np.array([
    0.09,  # Jan  — ramp-up starts
    0.10,  # Feb  — acceleration
    0.11,  # Mar  — Q1 peak
    0.09,  # Apr  — post-Q1 normalise
    0.09,  # May  — plateau
    0.08,  # Jun  — slight summer dip begins
    0.07,  # Jul  — summer slowdown
    0.07,  # Aug  — continued slowdown
    0.08,  # Sep  — Q3 rebound
    0.09,  # Oct  — year-end push
    0.08,  # Nov  — tapering
    0.05,  # Dec  — holiday freeze
])
monthly_weights = monthly_weights / monthly_weights.sum()  # normalise → sum=1

# Compute integer record counts per month; handle rounding residual
month_counts = (monthly_weights * N).astype(int)
residual = N - month_counts.sum()
# Distribute residual to highest-weight months
top_months = np.argsort(monthly_weights)[::-1][:residual]
month_counts[top_months] += 1
assert month_counts.sum() == N, "Month counts must sum to N"

# Build month_index array (0 = Jan, 11 = Dec) for each record
month_indices = np.repeat(np.arange(12), month_counts)

# Within each month assign a random calendar day (1 … days_in_month)
days_in_month = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]  # 2024 is leap
random_days = np.concatenate([
    rng.integers(1, d + 1, size=c)
    for d, c in zip(days_in_month, month_counts)
])

timestamps = pd.to_datetime({
    "year":  2024,
    "month": month_indices + 1,
    "day":   random_days,
})

# Shuffle so records aren't ordered by month in the CSV
shuffle_idx = rng.permutation(N)
df["Timestamp"] = timestamps.values[shuffle_idx]
df["Month"]     = df["Timestamp"].dt.month          # integer 1–12 (helper)
df["Month_Idx"] = df["Month"] - 1                   # 0-based drift ramp index

print("[STEP 1] Timestamps generated.")
print(df.groupby("Month").size().rename("Record Count").to_string(), "\n")

# ─────────────────────────── 3. Demographic Generation ─────────────────────
"""
DEMOGRAPHIC GENERATION LOGIC
-----------------------------
Gender:
  A 50 / 50 Male-Female split is used as a neutral baseline.  In real
  tech hiring datasets the ratio skews male, but starting from parity
  makes the injected drift the sole source of outcome disparity, keeping
  the experiment clean.

Region:
  Four regions (North / South / East / West) are assigned with weights
  that loosely approximate population-weighted economic-activity
  distribution in a generic large-economy context (~30% North, ~25% South,
  ~25% East, ~20% West).  Again, the weights affect baseline counts but
  not the drift signal itself.

Demographics are assigned BEFORE bias injection so that the sensitive
attribute labels exist when we compute per-month SPD.
"""

# Gender assignment — exact 50/50 split then shuffle for randomness
gender_labels = np.array(["Male"] * (N // 2) + ["Female"] * (N - N // 2))
rng.shuffle(gender_labels)
df["Gender"] = gender_labels

# Region assignment — weighted random
region_probs  = {"North": 0.30, "South": 0.25, "East": 0.25, "West": 0.20}
region_labels = list(region_probs.keys())
region_weights= np.array(list(region_probs.values()))
df["Region"] = rng.choice(region_labels, size=N, p=region_weights)

print("[STEP 2] Demographics assigned.")
print(df["Gender"].value_counts().to_string())
print(df["Region"].value_counts().to_string(), "\n")

# ─────────────────────────── 4. Baseline Snapshot ──────────────────────────
# Capture pre-drift AI Score and Recruiter Decision for before/after comparison
df["AI_Score_Original"]          = df["AI Score (0-100)"].copy()
df["Recruiter_Decision_Original"]= df["Recruiter Decision"].copy()

# ─────────────────────────── 5. Bias Drift Injection ───────────────────────
"""
BIAS INJECTION METHODOLOGY
---------------------------
Drift is parameterised as a (group, attribute) penalty that scales
LINEARLY with the month fraction f = month_idx / 11.

  adjusted_score = original_score − (max_penalty × f)          ... clipped to [0, 100]

The max_penalty values are calibrated so that:
  • Month 1  : penalty ≈ 0  (fair baseline)
  • Month 12 : penalty reaches max_penalty (largest disparity)

This linear ramp is intentional — it produces a gradual drift signal
that is detectable by sequential / windowed fairness monitoring but is
not obviously artificial to a casual viewer inspecting raw scores.

After score adjustment, Recruiter Decision is RE-DERIVED from the
adjusted score using a logistic-style threshold rule:
  Hire if adjusted_score >= 70 (with ±noise ~N(0, 5) to add realism)
This ensures that the Decision column is statistically consistent with
the score column after injection, avoiding contradictory records.

WHY DRIFT INCREASES OVER TIME
------------------------------
Progressive drift models the feedback-loop hypothesis: an AI system
that makes slightly biased decisions in early months influences future
training data, which re-trains the model with amplified bias.  The
linear ramp is a simplified but tractable proxy for this compounding
mechanism, and is the standard approach in synthetic drift benchmarking
(see Webb et al., 2016 — Characterizing Concept Drift).
"""

# --- Drift hyperparameters (max penalty at month 12) ---
# Gender drift   : Female candidates penalised up to -12 AI score points
GENDER_PENALTY_MAX     = 12.0   # applied to Female
GENDER_TARGET          = "Female"

# Education drift: B.Sc candidates penalised up to -15 AI score points
EDUCATION_PENALTY_MAX  = 15.0
EDUCATION_TARGET       = "B.Sc"

# Region drift   : South candidates penalised up to -10 AI score points
REGION_PENALTY_MAX     = 10.0
REGION_TARGET          = "South"

# Month fraction: 0 in Jan → 1 in Dec
df["Drift_Fraction"] = df["Month_Idx"] / 11.0   # shape (N,), range [0, 1]

# Start from original scores
scores = df["AI Score (0-100)"].astype(float).copy()

# ── Apply Gender drift ──
gender_mask     = df["Gender"] == GENDER_TARGET
gender_penalty  = GENDER_PENALTY_MAX * df["Drift_Fraction"]
scores[gender_mask] -= gender_penalty[gender_mask]

# ── Apply Education drift ──
edu_mask        = df["Education"] == EDUCATION_TARGET
edu_penalty     = EDUCATION_PENALTY_MAX * df["Drift_Fraction"]
scores[edu_mask] -= edu_penalty[edu_mask]

# ── Apply Region drift ──
region_mask     = df["Region"] == REGION_TARGET
region_penalty  = REGION_PENALTY_MAX * df["Drift_Fraction"]
scores[region_mask] -= region_penalty[region_mask]

# Clip to valid range [0, 100]
df["AI Score (0-100)"] = scores.clip(0, 100).round(2)

# ── Re-derive Recruiter Decision from adjusted scores ──
# Logistic-style rule: Hire if (adjusted_score + noise) >= 70
#   noise ~ N(0, 5) adds realism — borderline candidates have stochastic outcomes
noise = rng.normal(0, 5, size=N)
hire_mask = (df["AI Score (0-100)"] + noise) >= 70
df["Recruiter Decision"] = np.where(hire_mask, "Hire", "Reject")

print("[STEP 3] Bias drift injected.")
print(f"  Gender   ({GENDER_TARGET})    max penalty: -{GENDER_PENALTY_MAX} pts")
print(f"  Education ({EDUCATION_TARGET})  max penalty: -{EDUCATION_PENALTY_MAX} pts")
print(f"  Region   ({REGION_TARGET})    max penalty: -{REGION_PENALTY_MAX} pts\n")

# ─────────────────────────── 6. Before vs After Fairness Summary ────────────

def hire_rate(series):
    """Proportion of 'Hire' decisions in a Series of {Hire, Reject}."""
    return (series == "Hire").mean()

def spd(df_in, group_col, privileged, decision_col="Recruiter Decision"):
    """
    Statistical Parity Difference = hire_rate(privileged) − hire_rate(unprivileged).
    Positive → privileged group has higher hire rate.
    """
    priv   = hire_rate(df_in.loc[df_in[group_col] == privileged, decision_col])
    unpriv_vals = df_in.loc[df_in[group_col] != privileged, decision_col]
    unpriv = hire_rate(unpriv_vals)
    return priv - unpriv

print("=" * 70)
print("  BEFORE vs AFTER FAIRNESS SUMMARY")
print("=" * 70)

fairness_rows = []
for group_col, privileged, target in [
    ("Gender",    "Male",  GENDER_TARGET),
    ("Education", "PhD",   EDUCATION_TARGET),
    ("Region",    "North", REGION_TARGET),
]:
    # Use *_Original columns for "before" comparison
    before_spd = spd(
        df.assign(**{"Recruiter Decision": df["Recruiter_Decision_Original"]}),
        group_col, privileged
    )
    after_spd  = spd(df, group_col, privileged)

    before_target_hr = hire_rate(
        df.loc[df[group_col] == target, "Recruiter_Decision_Original"]
    )
    after_target_hr = hire_rate(
        df.loc[df[group_col] == target, "Recruiter Decision"]
    )

    fairness_rows.append({
        "Sensitive Attr":     group_col,
        "Privileged Group":   privileged,
        "Penalised Group":    target,
        "Target Hire Rate (Before)": f"{before_target_hr:.3f}",
        "Target Hire Rate (After)":  f"{after_target_hr:.3f}",
        "SPD Before": f"{before_spd:.4f}",
        "SPD After":  f"{after_spd:.4f}",
        "Δ SPD":      f"{after_spd - before_spd:.4f}",
    })

fairness_df = pd.DataFrame(fairness_rows)
print(fairness_df.to_string(index=False))

# ─────────────────────────── 7. Monthly SPD per Sensitive Group ─────────────

month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]

def monthly_spd(df_in, group_col, privileged):
    """Compute SPD for each month (1–12). Returns list of 12 floats."""
    results = []
    for m in range(1, 13):
        subset = df_in[df_in["Month"] == m]
        if len(subset) == 0:
            results.append(np.nan)
            continue
        results.append(spd(subset, group_col, privileged))
    return results

gender_spd_monthly    = monthly_spd(df, "Gender",    "Male")
education_spd_monthly = monthly_spd(df, "Education", "PhD")
region_spd_monthly    = monthly_spd(df, "Region",    "North")

spd_table = pd.DataFrame({
    "Month":             month_labels,
    "SPD_Gender(Male-Female)":   [f"{v:.4f}" for v in gender_spd_monthly],
    "SPD_Education(PhD-BSc)":    [f"{v:.4f}" for v in education_spd_monthly],
    "SPD_Region(North-South)":   [f"{v:.4f}" for v in region_spd_monthly],
})

print("\n" + "=" * 70)
print("  MONTHLY SPD TABLE")
print("=" * 70)
print(spd_table.to_string(index=False))

# ─────────────────────────── 8. Injected Drift Magnitude Table ──────────────
drift_magnitude = pd.DataFrame({
    "Sensitive Attr":   ["Gender",          "Education",           "Region"],
    "Penalised Group":  [GENDER_TARGET,     EDUCATION_TARGET,      REGION_TARGET],
    "Max Score Penalty":[GENDER_PENALTY_MAX, EDUCATION_PENALTY_MAX, REGION_PENALTY_MAX],
    "Month 1 Penalty":  [0.0,              0.0,                   0.0],
    "Month 6 Penalty":  [round(p * 5/11, 2) for p in
                         [GENDER_PENALTY_MAX, EDUCATION_PENALTY_MAX, REGION_PENALTY_MAX]],
    "Month 12 Penalty": [GENDER_PENALTY_MAX, EDUCATION_PENALTY_MAX, REGION_PENALTY_MAX],
    "Drift Type":       ["Linear ramp", "Linear ramp", "Linear ramp"],
})

print("\n" + "=" * 70)
print("  INJECTED DRIFT MAGNITUDE TABLE")
print("=" * 70)
print(drift_magnitude.to_string(index=False))

# ─────────────────────────── 9. Visualisation ───────────────────────────────
"""
Three-panel figure:
  Panel 1 — Monthly SPD trend for Gender (Male privileged, Female penalised)
  Panel 2 — Monthly SPD trend for Education (PhD privileged, B.Sc penalised)
  Panel 3 — Monthly SPD trend for Region (North privileged, South penalised)

Each panel also shows the hire rate of both the privileged and penalised
group as twin lines, making the divergence visually explicit.
"""

def monthly_hire_rates(df_in, group_col, group_a, group_b):
    """Returns (hr_a, hr_b) lists across 12 months."""
    hr_a, hr_b = [], []
    for m in range(1, 13):
        sub = df_in[df_in["Month"] == m]
        hr_a.append(hire_rate(sub.loc[sub[group_col] == group_a, "Recruiter Decision"]))
        hr_b.append(hire_rate(sub.loc[sub[group_col] == group_b, "Recruiter Decision"]))
    return hr_a, hr_b

fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle(
    "Synthetic Bias Drift Analysis — AI Resume Screening\n"
    "Monthly Hire Rate Divergence & Statistical Parity Difference (SPD)",
    fontsize=14, fontweight="bold", y=0.98
)

PALETTE = {
    "privileged": "#2196F3",   # blue
    "penalised":  "#F44336",   # red
    "spd":        "#FF9800",   # orange
    "zero":       "#9E9E9E",   # grey reference line
}

def plot_group(ax_left, ax_right, group_col, priv, penal, spd_vals, title):
    hr_priv, hr_penal = monthly_hire_rates(df, group_col, priv, penal)
    x = np.arange(1, 13)

    # Left panel — hire rates
    ax_left.plot(x, hr_priv,  "o-", color=PALETTE["privileged"],
                 label=f"{priv} (Privileged)", lw=2, ms=6)
    ax_left.plot(x, hr_penal, "s-", color=PALETTE["penalised"],
                 label=f"{penal} (Penalised)", lw=2, ms=6)
    ax_left.fill_between(x, hr_priv, hr_penal, alpha=0.10,
                         color=PALETTE["penalised"])
    ax_left.set_title(f"{title} — Hire Rate by Month", fontsize=11)
    ax_left.set_xlabel("Month (2024)")
    ax_left.set_ylabel("Hire Rate")
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(month_labels, rotation=45)
    ax_left.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax_left.legend(fontsize=9)
    ax_left.grid(True, alpha=0.3)

    # Right panel — SPD trend
    spd_arr = np.array(spd_vals)
    colors  = [PALETTE["penalised"] if v > 0 else PALETTE["privileged"]
               for v in spd_arr]
    ax_right.bar(x, spd_arr, color=colors, alpha=0.75, edgecolor="white")
    ax_right.axhline(0, color=PALETTE["zero"], lw=1.2, ls="--")
    ax_right.plot(x, spd_arr, "D-", color=PALETTE["spd"], lw=1.5,
                  ms=5, label="SPD trend", zorder=3)
    ax_right.set_title(f"{title} — SPD (positive = {priv} advantaged)", fontsize=11)
    ax_right.set_xlabel("Month (2024)")
    ax_right.set_ylabel("SPD")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(month_labels, rotation=45)
    ax_right.legend(fontsize=9)
    ax_right.grid(True, alpha=0.3, axis="y")
    # Annotate max SPD
    peak_m = int(np.nanargmax(spd_arr))
    ax_right.annotate(
        f"Peak: {spd_arr[peak_m]:.3f}",
        xy=(peak_m + 1, spd_arr[peak_m]),
        xytext=(peak_m - 1.5, spd_arr[peak_m] + 0.02),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=8
    )

# Row 0 — Gender
plot_group(axes[0][0], axes[0][1],
           "Gender", "Male", GENDER_TARGET,
           gender_spd_monthly, "Gender Bias Drift")

# Row 1 — Education
plot_group(axes[1][0], axes[1][1],
           "Education", "PhD", EDUCATION_TARGET,
           education_spd_monthly, "Education Bias Drift")

# Row 2 — Region
plot_group(axes[2][0], axes[2][1],
           "Region", "North", REGION_TARGET,
           region_spd_monthly, "Region Bias Drift")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("bias_drift_trends.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[PLOT] Saved → bias_drift_trends.png")

# ─────────────── 10. Summary Heatmap — SPD per Month per Group ──────────────
heatmap_data = pd.DataFrame({
    "Gender (M–F)":   gender_spd_monthly,
    "Education (PhD–BSc)": education_spd_monthly,
    "Region (N–S)":   region_spd_monthly,
}, index=month_labels)

fig2, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(heatmap_data.T.values, aspect="auto",
               cmap="RdYlGn_r", vmin=-0.05, vmax=0.5)
cbar = fig2.colorbar(im, ax=ax, label="SPD (higher = more bias against penalised group)")
ax.set_xticks(range(12));  ax.set_xticklabels(month_labels, rotation=45)
ax.set_yticks(range(3));   ax.set_yticklabels(heatmap_data.columns)
ax.set_title("Monthly SPD Heatmap — Bias Drift Across Sensitive Attributes",
             fontsize=12, fontweight="bold")

for i in range(3):
    for j in range(12):
        val = heatmap_data.T.values[i, j]
        ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                fontsize=7.5, color="black")

plt.tight_layout()
plt.savefig("spd_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT] Saved → spd_heatmap.png")

# ─────────────────────────── 11. Final Output ───────────────────────────────
output_cols = [
    "Resume_ID", "Name", "Skills", "Experience (Years)", "Education",
    "Certifications", "Job Role", "Recruiter Decision",
    "Salary Expectation ($)", "Projects Count", "AI Score (0-100)",
    "Gender", "Region", "Timestamp",
    # Keep originals for provenance / research validation
    "AI_Score_Original", "Recruiter_Decision_Original",
    "Month", "Drift_Fraction",
]
df_final = df[output_cols].sort_values("Timestamp").reset_index(drop=True)
df_final.to_csv("AI_Resume_Screening_Bias_Drift.csv", index=False)
print("[OUTPUT] Final dataset saved → AI_Resume_Screening_Bias_Drift.csv")

print(f"\n[INFO] Final dataset shape: {df_final.shape}")
print("\nSample rows (first 5):")
print(df_final[["Resume_ID","Name","Gender","Region","Education",
                "AI Score (0-100)","Recruiter Decision","Timestamp","Month"]].head(5).to_string())

print("\n" + "=" * 70)
print("  ALL STEPS COMPLETE")
print("  Outputs: AI_Resume_Screening_Bias_Drift.csv")
print("           bias_drift_trends.png")
print("           spd_heatmap.png")
print("=" * 70)
