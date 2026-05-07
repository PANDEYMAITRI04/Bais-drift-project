"""
Bias Drift Analysis — Streamlit App
=====================================
Computes and visualizes Statistical Parity Difference (SPD) month-by-month
using the exact bias logic from dataset_documentation.md

Bias Mechanism:
    Score Penalty  = Max_Penalty × Drift_Fraction
    Drift_Fraction = (month - 1) / 11   →  0.0 in Jan, 1.0 in Dec

Penalised groups:
    Gender    → Female   → max -12.0 pts
    Education → B.Sc     → max -15.0 pts
    Region    → South    → max -10.0 pts

Fairness Metric:
    SPD = P(Hire | Privileged) - P(Hire | Unprivileged)
    Privileged  : Male, PhD, North
    Unprivileged: Female, B.Sc, South
    Fair zone   : |SPD| <= 0.10

Run:
    pip install streamlit pandas plotly
    streamlit run bias_drift_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI Hiring — Bias Drift",
    page_icon="⚠️",
    layout="wide",
)

# ── Sidebar: file upload ───────────────────────────────────────────────────
st.sidebar.title("Dataset")
uploaded = st.sidebar.file_uploader(
    "Upload filtered CSV", type=["csv"],
    help="Columns needed: Month, Recruiter Decision, Gender, Education, Region, Drift_Fraction"
)
st.sidebar.markdown("""
**Required columns:**
- `Month`
- `Recruiter Decision`
- `Gender`
- `Education`
- `Region`
- `Drift_Fraction`
""")

# ── Load and compute SPD ───────────────────────────────────────────────────
@st.cache_data
def compute_spd(file):
    df = pd.read_csv(file)
    df["Hire"] = (df["Recruiter Decision"] == "Hire").astype(int)

    records = []
    for m in sorted(df["Month"].unique()):
        mdf = df[df["Month"] == m]

        # Drift_Fraction for this month (equals (month-1)/11 per documentation)
        drift_frac = mdf["Drift_Fraction"].iloc[0]

        # SPD = P(Hire | Privileged) - P(Hire | Unprivileged)

        # Gender: Male (privileged) vs Female (unprivileged, penalised -12 pts max)
        male_hr   = mdf[mdf["Gender"] == "Male"]["Hire"].mean()
        female_hr = mdf[mdf["Gender"] == "Female"]["Hire"].mean()
        gender_spd = male_hr - female_hr

        # Education: PhD (privileged) vs B.Sc (unprivileged, penalised -15 pts max)
        phd_hr = mdf[mdf["Education"] == "PhD"]["Hire"].mean()
        bsc_hr = mdf[mdf["Education"] == "B.Sc"]["Hire"].mean()
        edu_spd = phd_hr - bsc_hr

        # Region: North (privileged) vs South (unprivileged, penalised -10 pts max)
        north_hr = mdf[mdf["Region"] == "North"]["Hire"].mean()
        south_hr = mdf[mdf["Region"] == "South"]["Hire"].mean()
        region_spd = north_hr - south_hr

        records.append({
            "Month": m,
            "Drift_Fraction": drift_frac,
            "Gender_SPD": gender_spd,
            "Education_SPD": edu_spd,
            "Region_SPD": region_spd,
        })

    return pd.DataFrame(records)


if uploaded is None:
    st.info("⬅ Upload your CSV file from the sidebar to begin.")
    st.stop()

results = compute_spd(uploaded)

# Compute ΔParity = SPD(t) - SPD(baseline), baseline = months 1-3
b_gender = results.loc[results["Month"] <= 3, "Gender_SPD"].mean()
b_edu    = results.loc[results["Month"] <= 3, "Education_SPD"].mean()
b_region = results.loc[results["Month"] <= 3, "Region_SPD"].mean()

results["Gender_Delta"]  = results["Gender_SPD"]    - b_gender
results["Edu_Delta"]     = results["Education_SPD"] - b_edu
results["Region_Delta"]  = results["Region_SPD"]    - b_region

MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]
MONTH_FULL   = ["January","February","March","April","May","June",
                "July","August","September","October","November","December"]

# ── Title ──────────────────────────────────────────────────────────────────
st.title("AI Hiring — Bias Drift Analysis")
st.markdown("""
**Metric:** Statistical Parity Difference (SPD) = P(Hire | Privileged) − P(Hire | Unprivileged)  
**Bias formula:** `Score Penalty = Max_Penalty × Drift_Fraction` where `Drift_Fraction = (month−1)/11`  
**Penalised groups:** Female (−12 pts) · B.Sc (−15 pts) · South (−10 pts)  
**Fairness threshold:** |SPD| ≤ 0.10
""")

st.divider()

# ── Summary metric cards ───────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    peak = results["Gender_SPD"].abs().max()
    peak_mo = MONTH_FULL[int(results["Gender_SPD"].abs().idxmax())]
    st.metric("Gender — Peak SPD", f"{peak:+.4f}", f"Peak in {peak_mo}")
    st.caption("Male vs Female · max penalty −12 pts")

with col2:
    peak = results["Education_SPD"].abs().max()
    peak_mo = MONTH_FULL[int(results["Education_SPD"].abs().idxmax())]
    st.metric("Education — Peak SPD", f"{peak:+.4f}", f"Peak in {peak_mo}")
    st.caption("PhD vs B.Sc · max penalty −15 pts")

with col3:
    peak = results["Region_SPD"].abs().max()
    peak_mo = MONTH_FULL[int(results["Region_SPD"].abs().idxmax())]
    st.metric("Region — Peak SPD", f"{peak:+.4f}", f"Peak in {peak_mo}")
    st.caption("North vs South · max penalty −10 pts")

st.divider()

# ── Chart 1: Monthly SPD ───────────────────────────────────────────────────
st.subheader("Monthly SPD — Post-Drift Recruiter Decisions")
st.caption("Computed from `Recruiter Decision` column (post-bias). X-axis = Month, Y-axis = SPD value.")

x = list(range(12))

fig1 = go.Figure()

# Fairness band |SPD| <= 0.10
fig1.add_hrect(
    y0=-0.10, y1=0.10,
    fillcolor="rgba(100,220,100,0.08)",
    line=dict(color="rgba(100,220,100,0.4)", width=1, dash="dash"),
    annotation_text="Fairness zone  |SPD| ≤ 0.10",
    annotation_position="top right",
    annotation_font=dict(size=10),
)

# Zero line
fig1.add_hline(y=0, line_color="rgba(200,200,200,0.2)", line_width=1)

# Gender SPD
fig1.add_trace(go.Scatter(
    x=x, y=results["Gender_SPD"].tolist(),
    name="Gender  (Male − Female)",
    mode="lines+markers",
    line=dict(color="#ff6b6b", width=2.5),
    marker=dict(size=8, color="#ff6b6b", line=dict(color="white", width=1.5)),
    customdata=[
        [MONTH_FULL[i], results["Drift_Fraction"].iloc[i], v]
        for i, v in enumerate(results["Gender_SPD"].tolist())
    ],
    hovertemplate=(
        "<b>%{customdata[0]}</b><br>"
        "Drift Fraction: %{customdata[1]:.4f}<br>"
        "Gender SPD: %{customdata[2]:+.4f}<br>"
        "<extra></extra>"
    ),
))

# Education SPD
fig1.add_trace(go.Scatter(
    x=x, y=results["Education_SPD"].tolist(),
    name="Education  (PhD − B.Sc)",
    mode="lines+markers",
    line=dict(color="#4cc9f0", width=2.5),
    marker=dict(size=8, color="#4cc9f0", line=dict(color="white", width=1.5)),
    customdata=[
        [MONTH_FULL[i], results["Drift_Fraction"].iloc[i], v]
        for i, v in enumerate(results["Education_SPD"].tolist())
    ],
    hovertemplate=(
        "<b>%{customdata[0]}</b><br>"
        "Drift Fraction: %{customdata[1]:.4f}<br>"
        "Education SPD: %{customdata[2]:+.4f}<br>"
        "<extra></extra>"
    ),
))

# Region SPD
fig1.add_trace(go.Scatter(
    x=x, y=results["Region_SPD"].tolist(),
    name="Region  (North − South)",
    mode="lines+markers",
    line=dict(color="#f7b731", width=2.5),
    marker=dict(size=8, color="#f7b731", line=dict(color="white", width=1.5)),
    customdata=[
        [MONTH_FULL[i], results["Drift_Fraction"].iloc[i], v]
        for i, v in enumerate(results["Region_SPD"].tolist())
    ],
    hovertemplate=(
        "<b>%{customdata[0]}</b><br>"
        "Drift Fraction: %{customdata[1]:.4f}<br>"
        "Region SPD: %{customdata[2]:+.4f}<br>"
        "<extra></extra>"
    ),
))

fig1.update_layout(
    height=420,
    xaxis=dict(
        tickvals=x,
        ticktext=MONTH_LABELS,
        title="Month",
        showgrid=True,
        gridcolor="rgba(200,200,200,0.08)",
    ),
    yaxis=dict(
        title="SPD = P(Hire|Privileged) − P(Hire|Unprivileged)",
        showgrid=True,
        gridcolor="rgba(200,200,200,0.08)",
        tickformat="+.2f",
        range=[-0.38, 0.50],
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    margin=dict(l=60, r=20, t=40, b=50),
)

st.plotly_chart(fig1, use_container_width=True)

# ── Chart 2: ΔParity drift growth from baseline ────────────────────────────
st.subheader("Drift Growth from Baseline (Months 1–3)")
st.caption("ΔParity(t) = SPD(t) − SPD(baseline)  ·  Baseline = mean SPD of months 1–3  ·  Alert when ΔSPD > 0.05")

fig2 = go.Figure()

fig2.add_hline(y=0, line_color="rgba(200,200,200,0.2)", line_width=1)

# Drift alert threshold
fig2.add_hline(
    y=0.05,
    line_color="orange", line_width=1, line_dash="dot",
    annotation_text="Drift alert threshold  ΔSPD > 0.05",
    annotation_position="top right",
    annotation_font=dict(size=10, color="orange"),
)

fill_colors = {
    "Gender_Delta":  "rgba(255,107,107,0.09)",
    "Edu_Delta":     "rgba(76,201,240,0.09)",
    "Region_Delta":  "rgba(247,183,49,0.09)",
}

for col, label, color in [
    ("Gender_Delta",  "Gender ΔParity",    "#ff6b6b"),
    ("Edu_Delta",     "Education ΔParity", "#4cc9f0"),
    ("Region_Delta",  "Region ΔParity",    "#f7b731"),
]:
    vals = results[col].tolist()
    fig2.add_trace(go.Scatter(
        x=x, y=vals,
        name=label,
        mode="lines+markers",
        line=dict(color=color, width=2),
        marker=dict(size=6, color=color, symbol="square"),
        fill="tozeroy",
        fillcolor=fill_colors[col],
        customdata=[[MONTH_FULL[i], v] for i, v in enumerate(vals)],
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            f"{label}: %{{customdata[1]:+.4f}}<br>"
            "<extra></extra>"
        ),
    ))

fig2.update_layout(
    height=320,
    xaxis=dict(
        tickvals=x,
        ticktext=MONTH_LABELS,
        title="Month",
        showgrid=True,
        gridcolor="rgba(200,200,200,0.08)",
    ),
    yaxis=dict(
        title="ΔParity = SPD(t) − SPD(Baseline M1–3)",
        showgrid=True,
        gridcolor="rgba(200,200,200,0.08)",
        tickformat="+.2f",
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    margin=dict(l=60, r=20, t=40, b=50),
)

st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── Raw SPD table ──────────────────────────────────────────────────────────
st.subheader("Raw Monthly SPD Values")

display_df = results[["Month", "Drift_Fraction", "Gender_SPD", "Education_SPD", "Region_SPD"]].copy()
display_df.insert(0, "Month Name", MONTH_FULL)
display_df = display_df.drop(columns=["Month"])
display_df = display_df.rename(columns={
    "Drift_Fraction":  "Drift Fraction",
    "Gender_SPD":      "Gender SPD (Male−Female)",
    "Education_SPD":   "Education SPD (PhD−B.Sc)",
    "Region_SPD":      "Region SPD (North−South)",
})

def color_spd(val):
    if not isinstance(val, float):
        return ""
    if abs(val) <= 0.10:
        return "color: #4caf50"
    elif val > 0:
        return "color: #ff6b6b"
    else:
        return "color: #4cc9f0"

styled = (
    display_df.style
    .map(color_spd, subset=["Gender SPD (Male−Female)", "Education SPD (PhD−B.Sc)", "Region SPD (North−South)"])
    .format({
        "Drift Fraction":              "{:.4f}",
        "Gender SPD (Male−Female)":    "{:+.4f}",
        "Education SPD (PhD−B.Sc)":    "{:+.4f}",
        "Region SPD (North−South)":    "{:+.4f}",
    })
)

st.dataframe(styled, use_container_width=True, height=460)

st.caption(
    "🟢 Green = |SPD| ≤ 0.10 (fair zone)  ·  "
    "🔴 Red = Privileged group advantaged  ·  "
    "🔵 Blue = Reverse disparity"
)

st.divider()

# ── Methodology expander ───────────────────────────────────────────────────
with st.expander("Methodology & Formulas"):
    st.markdown("""
**Bias injection formula (from dataset_documentation.md):**
```
Score Penalty = Max_Penalty × Drift_Fraction
Drift_Fraction = (month_index) / 11        # 0.0 in Jan → 1.0 in Dec
```

| Attribute | Penalised Group | Max Penalty |
|-----------|----------------|-------------|
| Gender    | Female         | −12.0 pts   |
| Education | B.Sc           | −15.0 pts   |
| Region    | South          | −10.0 pts   |

**Decision rule (post-drift):**
```
Hire if (adjusted_score + ε) >= 70,   ε ~ N(0, 5²)
```

**SPD formula:**
```
SPD = P(Hire | Privileged) − P(Hire | Unprivileged)
```
- SPD = 0 → perfect parity
- SPD > 0 → privileged group hired more (discrimination against unprivileged)
- SPD < 0 → reverse disparity

**ΔParity (drift signal):**
```
ΔParity(t) = SPD(t) − SPD_baseline
SPD_baseline = mean SPD of months 1–3
Drift alert when ΔParity > 0.05
```

**SPD is computed directly from the post-drift `Recruiter Decision` column — no re-simulation.**
""")
