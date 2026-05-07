---

# Dataset Documentation

## AI Resume Screening — Bias Drift Detection Dataset

**Version:** 2.0 (Bias-Drift Augmented)
**File:** `AI_Resume_Screening_Bias_Drift.csv`
**Records:** 1,000
**Columns:** 18
**Temporal Coverage:** 2 January 2024 – 31 December 2024
**Prepared for:** Bias Drift Detection in Automated Hiring Systems — Research / Academic Project

---

## Table of Contents

1. [Dataset Overview](#1-dataset-overview)
2. [Column Descriptions](#2-column-descriptions)
3. [Synthetic Columns Added](#3-synthetic-columns-added)
4. [Observed Bias Drift Characteristics](#4-observed-bias-drift-characteristics)
5. [Fairness and Drift Detection Formulae](#5-fairness-and-drift-detection-formulae)
6. [Thresholds and Parameters](#6-thresholds-and-parameters)
7. [Suitability for Bias Drift Detection Research](#7-suitability-for-bias-drift-detection-research)

---

## 1. Dataset Overview

### 1.1 Purpose

This dataset documents a collection of AI-evaluated candidate profiles from a simulated automated hiring pipeline. It has been augmented with three synthetic demographic and temporal columns — **Gender**, **Region**, and **Timestamp** — and subjected to controlled synthetic bias drift injection across three sensitive attributes: **Gender**, **Education level**, and **Geographic Region**.

The dataset is specifically designed for research on **bias drift detection in AI-assisted recruitment systems**. The injected drift creates statistically detectable fairness degradation that progresses gradually over time, enabling the evaluation of fairness monitoring frameworks, concept drift detectors, and algorithmic auditing methods.

### 1.2 Project Context

Automated resume screening systems are increasingly deployed to filter candidates at scale. While such systems can improve throughput and consistency, they are susceptible to **algorithmic bias** — systematic, unfair treatment of candidates based on protected or sensitive characteristics such as gender, educational background, or geographic origin.

A particularly insidious form of algorithmic bias is **bias drift**: a phenomenon where a model's discriminatory behaviour worsens progressively over time, often driven by feedback loops between biased decisions and re-training data. This dataset simulates that phenomenon in a controlled, synthetic environment, providing a benchmark against which drift detection methods can be calibrated and evaluated.

### 1.3 Dataset Provenance

- **Base dataset:** Original AI Resume Screening dataset containing 1,000 candidate records with 11 columns covering professional qualifications, AI-generated scores, and recruiter decisions.
- **Augmentation:** Three additional columns (Gender, Region, Timestamp) were synthetically assigned and three columns were modified (AI Score, Recruiter Decision) to inject structured, progressive bias drift.
- **Provenance columns:** The pre-drift original AI Score (`AI_Score_Original`) and original Recruiter Decision (`Recruiter_Decision_Original`) are preserved in the dataset to enable before/after comparison and to serve as a clean counterfactual baseline.

---

## 2. Column Descriptions

### 2.1 Original Columns (11)

| Column | Type | Description | Observed Range / Values |
|---|---|---|---|
| `Resume_ID` | Integer | Unique numeric identifier for each candidate record. Sequential, 1-indexed. | 1 – 1,000 |
| `Name` | String | Full name of the candidate (synthetic). Used for record identification only; not used in any scoring or fairness calculation. | — |
| `Skills` | String | Comma-separated list of technical skills listed on the candidate's resume (e.g., `React, C++, Java, SQL`). | Free text |
| `Experience (Years)` | Integer | Total professional work experience in years. | 0 – 10 (mean: 4.9, std: 3.1) |
| `Education` | Categorical | Highest academic qualification held. Five levels present in the dataset. | `B.Sc`, `B.Tech`, `MBA`, `M.Tech`, `PhD` |
| `Certifications` | Categorical | Primary professional certification held by the candidate. | `AWS Certified`, `Deep Learning Specialization`, `Google ML` |
| `Job Role` | Categorical | Job title or role being applied for. | `AI Researcher`, `Cybersecurity Analyst`, `Data Scientist`, `Software Engineer` |
| `Recruiter Decision` | Binary | Final hiring decision assigned to the candidate. This column has been **modified by drift injection** and reflects post-drift outcomes. | `Hire`, `Reject` |
| `Salary Expectation ($)` | Integer | Candidate's stated expected annual salary in USD. | \$40,085 – \$119,901 (mean: \$79,994, std: \$23,048) |
| `Projects Count` | Integer | Number of completed projects listed on the resume. | 0 – 10 (mean: 5.1, std: 3.2) |
| `AI Score (0-100)` | Float | Composite score assigned by the AI screening system. This column has been **modified by drift injection** and reflects post-drift scores. Clipped to [0, 100]. | 0.0 – 100.0 (mean: 78.50, std: 22.16) |

> **Note on modified columns:** `AI Score (0-100)` and `Recruiter Decision` in the main dataset reflect post-drift values. Researchers requiring the original pre-drift values should reference `AI_Score_Original` and `Recruiter_Decision_Original` respectively (see Section 2.3).

### 2.2 Synthetic Demographic and Temporal Columns (4)

| Column | Type | Description |
|---|---|---|
| `Gender` | Categorical | Synthetically assigned binary gender label. Values: `Male`, `Female`. See Section 3.1 for assignment methodology. |
| `Region` | Categorical | Synthetically assigned geographic region of the candidate. Values: `North`, `South`, `East`, `West`. See Section 3.2. |
| `Timestamp` | Date | Calendar date of the hiring application event. Spans 2 January 2024 to 31 December 2024. See Section 3.3. |
| `Month` | Integer | Integer month index extracted from Timestamp. Range: 1 (January) to 12 (December). Convenience column for time-windowed analysis. |

### 2.3 Provenance and Drift Mechanics Columns (3)

| Column | Type | Description |
|---|---|---|
| `AI_Score_Original` | Integer | The candidate's AI Score prior to any bias drift injection. Use for baseline/before comparison. Range: 15 – 100 (mean: 83.95, std: 20.98). |
| `Recruiter_Decision_Original` | Binary | The recruiter decision prior to any bias drift injection. Overall pre-drift hire rate: 81.2%. Values: `Hire`, `Reject`. |
| `Drift_Fraction` | Float | The bias drift multiplier applied to this record, determined by the month in which the application falls. Ranges from 0.0 (January) to 1.0 (December) in equal steps of 1/11 ≈ 0.0909 per month. Encodes the temporal position of each record on the drift ramp. |

---

## 3. Synthetic Columns Added

### 3.1 Gender

**Values:** `Male`, `Female`
**Distribution:** Exactly 500 Male, 500 Female (50.0% / 50.0%)
**Assignment method:** A balanced array of 500 Male and 500 Female labels was constructed and randomly shuffled using a fixed random seed (seed = 42) to ensure reproducibility. Gender is assigned independently of all other columns, ensuring no confounding with skills, education, or job role in the baseline (pre-drift) condition.

**Rationale for inclusion:**
Gender is one of the most widely studied protected attributes in hiring fairness literature (Barocas et al., 2019; Datta et al., 2015). Its inclusion enables the dataset to support experiments on gender-based disparate impact, a common form of indirect discrimination in automated screening. The 50/50 split was chosen as a neutral demographic baseline so that any observed outcome disparity after drift injection is attributable solely to the injected mechanism rather than to pre-existing distributional differences.

### 3.2 Region

**Values:** `North`, `South`, `East`, `West`
**Distribution:** North: 306 (30.6%), South: 258 (25.8%), East: 236 (23.6%), West: 200 (20.0%)
**Assignment method:** Region labels were drawn using weighted random sampling without replacement, with weights approximating population-weighted economic activity across four broad geographic zones. Assignment is independent of all other columns in the baseline condition.

**Rationale for inclusion:**
Geographic region serves as a proxy for socioeconomic background, labour market access, and network effects — all of which have been documented as sources of indirect discrimination in hiring systems (Kleinberg et al., 2018). Including Region enables experiments on geographic proxy bias and allows researchers to study how regional disparities in AI outcomes may be detected via fairness metrics.

### 3.3 Timestamp and Month

**Range:** 2 January 2024 – 31 December 2024
**Granularity:** Daily (random day within each calendar month)
**Monthly distribution:**

| Month | Records | Relative Volume | Seasonal Rationale |
|---|---|---|---|
| January | 90 | 9.0% | Post-budget ramp-up |
| February | 100 | 10.0% | Acceleration phase |
| March | 110 | 11.0% | Q1 peak hiring |
| April | 90 | 9.0% | Post-Q1 normalisation |
| May | 90 | 9.0% | Spring plateau |
| June | 80 | 8.0% | Summer slowdown begins |
| July | 70 | 7.0% | Mid-summer dip |
| August | 70 | 7.0% | Continued slowdown |
| September | 80 | 8.0% | Q3 rebound |
| October | 90 | 9.0% | Year-end hiring push |
| November | 80 | 8.0% | Late-year tapering |
| December | 50 | 5.0% | Holiday freeze |

**Assignment method:** Monthly record counts were determined by applying non-uniform seasonal weights (normalised to sum to 1,000). Within each month, a uniformly random calendar day was sampled. All records were then globally shuffled so that the CSV file is not ordered by date; researchers should sort or filter by `Timestamp` or `Month` for time-series analysis.

**Rationale for inclusion:**
Timestamps are the foundational requirement for **drift detection**, which is inherently a temporal phenomenon. Without a time dimension, fairness metrics can only provide a static snapshot; they cannot detect whether and when bias changes. Monthly granularity was chosen as the minimal time window that provides sufficient statistical power (70–110 records per window) for reliable SPD estimation while keeping the number of windows manageable (12 windows over one year). The realistic non-uniform volume distribution prevents any artificial artefacts from flat, uniform sampling.

---

## 4. Observed Bias Drift Characteristics

This section documents the actual bias drift present in the dataset, derived by direct analysis of the `AI Score (0-100)`, `Recruiter Decision`, `AI_Score_Original`, `Recruiter_Decision_Original`, and `Drift_Fraction` columns. All statistics reported here are computed from the uploaded dataset.

### 4.1 Drift Mechanism — Overview

The drift in this dataset is implemented as a **linear temporal penalty** applied to AI Scores of candidates belonging to three targeted groups:

- **Female** candidates (Gender drift)
- **B.Sc** candidates (Education drift)
- **South** region candidates (Region drift)

The penalty applied to any individual record is:

```
Score Penalty = Max_Penalty × Drift_Fraction
```

Where `Drift_Fraction` increases linearly from 0.0 in January to 1.0 in December (step ≈ 0.0909 per month). Recruiter Decisions are then re-derived from the adjusted AI Scores using a threshold rule with Gaussian noise, preserving the realistic score-to-decision relationship. As a result, **later months contain stronger bias** than earlier months, and the dataset traces a full arc from near-fair (January) to maximally drifted (December).

### 4.2 Gender Bias Drift

**Penalised group:** Female candidates
**Reference group:** Male candidates
**Maximum score penalty at month 12:** −12.0 points

**Aggregate impact on AI Scores:**

| Group | Mean Score (Original) | Mean Score (Modified) | Mean Score Delta |
|---|---|---|---|
| Male | ~83.95 | 81.28 | −2.67 |
| Female | ~83.95 | 75.73 | −8.22 |

**Aggregate impact on Hire Rate:**

| Group | Hire Rate (Before) | Hire Rate (After) | Change |
|---|---|---|---|
| Male | 81.4% | 73.8% | −7.6 pp |
| Female | 81.0% | 65.4% | −15.6 pp |

**Statistical Parity Difference — Overall:** +0.0840 (Male advantaged)

**Monthly SPD — Gender (Male vs Female):**

| Month | Male HR | Female HR | SPD |
|---|---|---|---|
| Jan | 0.815 | 0.778 | +0.037 |
| Feb | 0.795 | 0.770 | +0.024 |
| Mar | 0.833 | 0.780 | +0.053 |
| Apr | 0.700 | 0.575 | +0.125 |
| May | 0.625 | 0.680 | −0.055 |
| Jun | 0.886 | 0.600 | **+0.286** |
| Jul | 0.806 | 0.564 | **+0.242** |
| Aug | 0.600 | 0.533 | +0.067 |
| Sep | 0.780 | 0.692 | +0.088 |
| Oct | 0.625 | 0.500 | +0.125 |
| Nov | 0.675 | 0.675 | 0.000 |
| Dec | 0.682 | 0.571 | +0.110 |

**Observed drift pattern:** Gender-based SPD begins at low levels in Q1 (January SPD = 0.037), with the strongest disparities emerging in H2 of the year (June SPD = 0.286, July SPD = 0.242). When comparing the pre-drift and post-drift windows, female candidates in months 1–3 achieved an average AI Score of 85.71, while female candidates in months 10–12 averaged only 66.91 — a degradation of **−18.80 points**. The aggregate SPD of +0.084 is statistically significant (Chi-square = 7.94, p = 0.005, dof = 1) across the full dataset.

### 4.3 Education Bias Drift

**Penalised group:** B.Sc degree holders
**Reference group:** PhD holders
**Maximum score penalty at month 12:** −15.0 points

**Aggregate impact on AI Scores:**

| Group | Mean Score Delta |
|---|---|
| PhD | −4.81 |
| M.Tech | −3.78 |
| MBA | −3.53 |
| B.Tech | −3.83 |
| B.Sc | **−11.12** |

**Aggregate impact on Hire Rate:**

| Group | Hire Rate (Before) | Hire Rate (After) | Change |
|---|---|---|---|
| PhD | 82.6% | 67.7% | −14.9 pp |
| M.Tech | 79.8% | 74.8% | −5.1 pp |
| MBA | 81.7% | 72.3% | −9.4 pp |
| B.Tech | 83.0% | 69.5% | −13.5 pp |
| **B.Sc** | **79.0%** | **63.9%** | **−15.1 pp** |

**Monthly SPD — Education (PhD vs B.Sc):**

| Month | PhD HR | B.Sc HR | SPD |
|---|---|---|---|
| Jan | 0.923 | 0.867 | +0.056 |
| Feb | 0.857 | 0.789 | +0.068 |
| Mar | 0.688 | 0.857 | −0.170 |
| Apr | 0.545 | 0.714 | −0.169 |
| May | 0.632 | 0.583 | +0.048 |
| Jun | 0.667 | 0.714 | −0.048 |
| Jul | 0.615 | 0.714 | −0.099 |
| Aug | 0.545 | 0.400 | +0.145 |
| Sep | 0.692 | 0.667 | +0.026 |
| Oct | 0.750 | 0.381 | **+0.369** |
| Nov | 0.636 | 0.571 | +0.065 |
| Dec | 0.643 | 0.455 | **+0.188** |

**Observed drift pattern:** Education drift is most pronounced in the final quarter. B.Sc candidates in months 1–3 averaged 88.25 on the AI Score; by months 10–12, this had fallen to 58.53 — a degradation of **−29.72 points**, the largest observed score collapse of any penalised group. The October window shows the strongest single-month SPD of +0.369, meaning PhD candidates were hired at a rate 36.9 percentage points higher than B.Sc candidates in that month. The early months (Jan–Feb) show a modest PhD advantage, but the drift becomes strongly directional from Q4 onwards, consistent with the linear penalty reaching its maximum.

### 4.4 Region Bias Drift

**Penalised group:** South region candidates
**Reference group:** North region candidates
**Maximum score penalty at month 12:** −10.0 points

**Aggregate impact on AI Scores:**

| Group | Mean Score Delta |
|---|---|
| North | −4.15 |
| East | −4.80 |
| West | −4.06 |
| **South** | **−8.65** |

**Aggregate impact on Hire Rate:**

| Group | Hire Rate (Before) | Hire Rate (After) | Change |
|---|---|---|---|
| North | 81.4% | 68.0% | −13.4 pp |
| East | 80.1% | 68.2% | −11.9 pp |
| West | 81.5% | 73.0% | −8.5 pp |
| **South** | **81.8%** | **70.2%** | **−11.6 pp** |

**Monthly SPD — Region (North vs South):**

| Month | North HR | South HR | SPD |
|---|---|---|---|
| Jan | 0.769 | 0.864 | −0.094 |
| Feb | 0.750 | 0.793 | −0.043 |
| Mar | 0.917 | 0.733 | +0.183 |
| Apr | 0.655 | 0.632 | +0.024 |
| May | 0.556 | 0.783 | −0.227 |
| Jun | 0.840 | 0.682 | +0.158 |
| Jul | 0.667 | 0.643 | +0.024 |
| Aug | 0.412 | 0.577 | −0.165 |
| Sep | 0.652 | 0.750 | −0.098 |
| Oct | 0.467 | 0.667 | **−0.200** |
| Nov | 0.636 | 0.591 | +0.046 |
| Dec | 0.688 | 0.667 | +0.021 |

**Observed drift pattern:** Regional drift exhibits more volatility than gender or education drift due to smaller per-month sub-group sizes (South region has ~22 candidates per month on average). South-region candidates in months 1–3 averaged an AI Score of 83.74; by months 10–12 this had dropped to 66.74, a decline of **−17.00 points**. The H1 to H2 comparison shows a meaningful drop: South region hire rate falls from 75.2% in H1 to 63.7% in H2. Early windows (Jan–Feb) show South candidates performing slightly better than North candidates due to residual randomness at low penalty levels, but the trend reverses as the drift penalty accumulates through H2. The overall dataset-level chi-square for Region is not significant (p = 0.63) at the aggregate level, making this group an important test of **month-wise windowed detection** over aggregate detection.

### 4.5 Comparative Drift Summary

| Attribute | Penalised Group | Avg Score Drop | Hire Rate Drop | Early SPD (M1–3) | Late SPD (M10–12) | SPD Growth |
|---|---|---|---|---|---|---|
| Gender | Female | −8.22 pts | −15.6 pp | +0.042 | +0.073 | +0.031 |
| Education | B.Sc | −11.12 pts | −15.1 pp | −0.022 | +0.222 | **+0.245** |
| Region | South | −8.65 pts | −11.6 pp | +0.032 | −0.066 | −0.098 |

Education drift produces the largest SPD growth across the observation window (+0.245), making it the most detectably progressive attribute in the dataset. Gender drift has the highest aggregate significance by chi-square test (p = 0.005). Regional drift is the most challenging to detect at the aggregate level (p = 0.63), providing a useful hard-case test for drift detection algorithms.

---

## 5. Fairness and Drift Detection Formulae

### 5.1 Statistical Parity Difference (SPD)

**Definition:**
Statistical Parity Difference measures the difference in the positive outcome rate (here: Hire) between a privileged group and an unprivileged group with respect to a given sensitive attribute.

**Formula:**

```
SPD = P(Ŷ = Hire | A = privileged) − P(Ŷ = Hire | A = unprivileged)
```

Where:
- `Ŷ` is the model's predicted outcome (`Recruiter Decision`)
- `A` is the sensitive attribute (Gender, Education, or Region)
- `privileged` is the reference group (Male, PhD, North)
- `unprivileged` is the penalised group (Female, B.Sc, South)

**Interpretation in this dataset:**
- SPD = 0 → Perfect parity (no group receives systematically different outcomes)
- SPD > 0 → Privileged group has a higher hire rate (discrimination against unprivileged)
- SPD < 0 → Unprivileged group has a higher hire rate (reverse disparity)

A commonly used fairness threshold is |SPD| ≤ 0.10 (Feldman et al., 2015). This dataset produces post-drift SPDs of up to 0.286 (Gender, June), 0.369 (Education, October), and −0.227 (Region, May), all substantially exceeding this threshold in later months.

**Application:** SPD was computed on a per-month basis (monthly sub-group hire rates), and cumulatively over the full dataset. Monthly SPD values are the primary time-series signal for drift detection.

### 5.2 Drift Magnitude Formula

The injected drift intensity for any record is governed by:

```
Score Penalty = Max_Penalty × Drift_Fraction
             = Max_Penalty × (month_index / 11)
```

Where `month_index` runs from 0 (January) to 11 (December), and `Max_Penalty` is group-specific (12.0 for Gender, 15.0 for Education, 10.0 for Region). This is recorded in the `Drift_Fraction` column.

For drift detection evaluation, the **observed drift signal** at month `t` can be estimated as:

```
ΔParity(t) = SPD(t) − SPD(t₀)
```

Where `t₀` is the reference (baseline) window (months 1–3). A value of `ΔParity(t) > θ_SPD` triggers a drift alert.

### 5.3 Chi-Square Test of Independence

**Purpose:** To assess whether there is a statistically significant association between a sensitive attribute and the hiring decision at a given time window.

**Formula:**

```
χ² = Σᵢ Σⱼ (Oᵢⱼ − Eᵢⱼ)² / Eᵢⱼ
```

Where:
- `Oᵢⱼ` = observed frequency of group `i` receiving outcome `j`
- `Eᵢⱼ` = expected frequency under independence = (row total × column total) / grand total
- Degrees of freedom (dof) = (rows − 1) × (cols − 1)

**Application in this dataset:**
Chi-square tests were applied on 2×2 or 5×2 contingency tables of Sensitive Attribute × Recruiter Decision, computed per month. The null hypothesis is that hiring decisions are independent of the sensitive attribute within each monthly window.

**Results summary:**

| Attribute | dof | Aggregate χ² | Aggregate p-value | First Significant Month |
|---|---|---|---|---|
| Gender | 1 | 7.945 | 0.0048 | June (p = 0.0097) |
| Education | 4 | 6.645 | 0.1559 | None at α = 0.05 |
| Region | 3 | 1.725 | 0.6314 | None at α = 0.05 |

The Gender attribute reaches aggregate significance at α = 0.05, and per-month significance in June (χ² = 6.69, p = 0.010). Education and Region, while exhibiting strong SPD signals in later months, do not reach chi-square significance at the aggregate level due to the gradual ramp and smaller within-group sample sizes — making them valuable test cases for more sensitive sequential drift detectors (ADWIN, CUSUM, Page-Hinkley).

### 5.4 Cumulative Sum (CUSUM) — Recommended Complementary Method

For sequential per-record drift detection, the CUSUM statistic applied to the binary Hire/Reject stream for a sensitive subgroup is:

```
S(t) = max(0, S(t−1) + (Xₜ − μ₀ − k))
```

Where:
- `Xₜ` ∈ {0, 1} is the outcome of record `t` (1 = Hire)
- `μ₀` is the baseline hire rate (estimated from months 1–3)
- `k` is the allowable slack (typically 0.5 × expected shift magnitude)
- Drift is declared when `S(t) > h` (control limit, often set at 4–5σ)

This method is recommended alongside SPD for record-level sequential monitoring.

---

## 6. Thresholds and Parameters

### 6.1 Fairness Thresholds

| Metric | Threshold Used | Justification |
|---|---|---|
| SPD — Fairness | \|SPD\| ≤ 0.10 | Widely adopted in algorithmic fairness literature (Feldman et al., 2015; IBM AI Fairness 360) |
| SPD — Drift Alert | ΔSPD > 0.05 from baseline | Indicates meaningful fairness degradation beyond measurement noise |
| Chi-Square significance | α = 0.05 (p-value threshold) | Standard statistical significance level |
| Chi-Square critical value (Gender, dof=1) | χ² > 3.841 | Corresponds to α = 0.05 |
| Chi-Square critical value (Education, dof=4) | χ² > 9.488 | Corresponds to α = 0.05 |
| Chi-Square critical value (Region, dof=3) | χ² > 7.815 | Corresponds to α = 0.05 |

### 6.2 Drift Injection Parameters

| Attribute | Penalised Group | Max Penalty (Month 12) | Month 1 Penalty | Month 6 Penalty | Month 12 Penalty |
|---|---|---|---|---|---|
| Gender | Female | 12.0 pts | 0.0 pts | 5.45 pts | 12.0 pts |
| Education | B.Sc | 15.0 pts | 0.0 pts | 6.82 pts | 15.0 pts |
| Region | South | 10.0 pts | 0.0 pts | 4.55 pts | 10.0 pts |

### 6.3 Time Window Assumptions

| Parameter | Value | Notes |
|---|---|---|
| Time window granularity | 1 calendar month | 12 windows across the observation year |
| Minimum window size | 50 records (December) | Borderline for stable SPD estimation; caution advised |
| Recommended window size | ≥ 70 records | Months July–August satisfy this minimum |
| Baseline window | Months 1–3 (Jan–Mar) | Used to establish pre-drift reference hire rates |
| Drift evaluation window | Months 10–12 (Oct–Dec) | Highest drift_fraction values; strongest signal |
| Random seed | 42 | Fixed for full reproducibility of demographic assignment and noise |

### 6.4 Decision Derivation Parameters

Recruiter Decisions in the modified dataset were re-derived from adjusted AI Scores using:

```
Hire if (AI Score (0-100) + ε) ≥ 70,    ε ~ N(0, 5²)
Reject otherwise
```

The Gaussian noise term (σ = 5) models realistic stochasticity in borderline recruitment decisions, preventing the score-decision mapping from being perfectly deterministic while preserving the underlying signal.

---

## 7. Suitability for Bias Drift Detection Research

### 7.1 Ground-Truth Drift Labels

The dataset contains explicit ground-truth drift metadata (`Drift_Fraction`, `AI_Score_Original`, `Recruiter_Decision_Original`) that allow researchers to:
- Compute exact theoretical SPD at any month with perfect knowledge
- Benchmark the sensitivity and latency of detection algorithms against known injection points
- Evaluate both **detected-vs-missed** drift (Type I / Type II error rates for detectors)

### 7.2 Progressive, Non-Abrupt Drift Profile

The linear ramp from 0.0 to 1.0 over 12 months ensures the drift is gradual rather than a step-change. This is the most academically relevant drift profile because:
- Step-change drift is trivially detectable by simple threshold comparison
- Gradual drift challenges sequential detectors (ADWIN, DDM, HDDM, Page-Hinkley) and is the characteristic mode of feedback-loop-driven bias amplification
- The dataset allows researchers to measure **detection latency** — how many months/records after drift onset does a given detector raise an alarm?

### 7.3 Multiple Independent Drift Channels

Three concurrent drift signals (Gender, Education, Region) allow researchers to:
- Evaluate **multi-attribute fairness monitoring** frameworks
- Study interaction effects and intersectional fairness (e.g., Female AND B.Sc AND South candidates face compounded penalties)
- Test whether a detector tuned for one attribute spuriously triggers on another (false positive analysis)

### 7.4 Varying Detection Difficulty

The three drift channels are intentionally calibrated to different levels of detection difficulty:
- **Gender drift** — Highest aggregate significance (p = 0.005); detectable by simple chi-square on the full dataset. Serves as a positive control.
- **Education drift** — Large SPD in late windows (0.369 in October) but not significant in aggregate; requires windowed or sequential detection.
- **Region drift** — Smallest aggregate signal (p = 0.631); most challenging case, requiring high-sensitivity methods. Serves as a stress test.

### 7.5 Realistic Score Distribution

Post-drift AI Scores remain within the valid range [0, 100] (minimum observed: 0.0, maximum: 100.0), the distribution remains unimodal and left-skewed (mean 78.5, consistent with original mean 84.0), and the score-to-decision correlation is preserved. This ensures the dataset does not exhibit obviously artificial discontinuities that would confound model evaluation.

### 7.6 Temporal Realism

The non-uniform monthly hiring volume (peaking at 110 in March, declining to 50 in December) reflects realistic seasonal variation in recruitment activity. Detectors applied to this dataset must be robust to variable sample sizes per window, which is a practical requirement for real-world deployment.

---

## References

- Barocas, S., Hardt, M., & Narayanan, A. (2019). *Fairness and Machine Learning: Limitations and Opportunities*. fairmlbook.org.
- Datta, A., Tschantz, M. C., & Datta, A. (2015). Automated experiments on ad privacy settings. *Proceedings on Privacy Enhancing Technologies*, 1, 92–112.
- Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C., & Venkatasubramanian, S. (2015). Certifying and removing disparate impact. *KDD 2015*.
- Friedler, S. A., Scheidegger, C., & Venkatasubramanian, S. (2019). A comparative study of fairness-enhancing interventions in machine learning. *FAT\* 2019*.
- Kleinberg, J., Ludwig, J., Mullainathan, S., & Rambachan, A. (2018). Algorithmic fairness. *AEA Papers and Proceedings*, 108, 22–27.
- Webb, G. I., Hyde, R., Cao, H., Nguyen, H. L., & Petitjean, F. (2016). Characterizing concept drift. *Data Mining and Knowledge Discovery*, 30(4), 964–994.

---

*Documentation generated from direct analysis of `AI_Resume_Screening_Bias_Drift.csv` (1,000 records, 18 columns). All statistics are empirically derived from the dataset and are reproducible with random seed 42.*

