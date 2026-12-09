#!/usr/bin/env python3
"""Streamlit demo for Part 6 A1_RW LNP organ-selective design tool."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "model_package"
TAB = ROOT / "data"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT))

import predictor  # noqa: E402
from design_ops import OP_HELP, RXNS, enumerate_operator  # noqa: E402

# Project palette (aligned with output/common/plot_style.py)
C = {
    "navy": "#0D3B66",
    "amber": "#EE964B",
    "teal": "#2A9D8F",
    "brick": "#C73E1D",
    "text": "#1C2430",
    "muted": "#5B6775",
    "line": "#D5DCE3",
    "paper": "#F3F6F8",
    "card": "#FFFFFF",
    "ink": "#0B1F33",
}

EXAMPLE_SMILES = {
    "Library hit (LIB-1)": (
        r"CC/C=C\C/C=C\C/C=C\C/C=C\C/C=C\CCCC(=O)OC(C/C=C\CCCCCCCCOC(=O)"
        r"CCN(CCCN(CC)CC)CCC(=O)OCCCCCCCC/C=C\CC(CCCCCC)OC(=O)CCC/C=C\C/C=C\C/C=C\C/C=C\C/C=C\CC)CCCCCC"
    ),
}


def inject_css() -> None:
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@500;600&display=swap');

html, body, [class*="css"]  {{
  font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
  color: {C["text"]};
}}
.stApp {{
  background:
    radial-gradient(1200px 500px at 8% -10%, rgba(13,59,102,0.10), transparent 55%),
    radial-gradient(900px 420px at 92% 0%, rgba(42,157,143,0.10), transparent 50%),
    linear-gradient(180deg, #F7FAFC 0%, #EEF3F7 100%);
}}
.block-container {{
  padding-top: 1.4rem;
  padding-bottom: 3rem;
  max-width: 1180px;
}}
header[data-testid="stHeader"] {{
  background: rgba(247,250,252,0.75);
  backdrop-filter: blur(8px);
}}
.hero {{
  border: 1px solid {C["line"]};
  background: linear-gradient(135deg, rgba(255,255,255,0.92), rgba(232,241,247,0.88));
  border-radius: 18px;
  padding: 1.35rem 1.5rem 1.2rem 1.5rem;
  margin-bottom: 1.1rem;
  box-shadow: 0 10px 30px rgba(13,59,102,0.06);
}}
.hero h1 {{
  font-family: "IBM Plex Serif", Georgia, serif;
  font-size: 1.85rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: {C["ink"]};
  margin: 0 0 0.35rem 0;
}}
.hero p {{
  margin: 0;
  color: {C["muted"]};
  font-size: 0.98rem;
  line-height: 1.55;
  max-width: 52rem;
}}
.badge-row {{
  display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.85rem;
}}
.badge {{
  display: inline-flex; align-items: center;
  border: 1px solid {C["line"]};
  background: {C["card"]};
  color: {C["navy"]};
  border-radius: 999px;
  padding: 0.22rem 0.7rem;
  font-size: 0.78rem;
  font-weight: 500;
}}
.metric-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.75rem;
  margin: 0.4rem 0 1rem 0;
}}
@media (max-width: 900px) {{
  .metric-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.metric-card {{
  background: {C["card"]};
  border: 1px solid {C["line"]};
  border-radius: 14px;
  padding: 0.85rem 0.95rem;
  box-shadow: 0 6px 18px rgba(13,59,102,0.04);
}}
.metric-card .label {{
  font-size: 0.75rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: {C["muted"]};
  margin-bottom: 0.25rem;
}}
.metric-card .value {{
  font-size: 1.45rem;
  font-weight: 600;
  color: {C["ink"]};
  line-height: 1.1;
}}
.metric-card .hint {{
  margin-top: 0.28rem;
  font-size: 0.78rem;
  color: {C["muted"]};
}}
.section-title {{
  font-family: "IBM Plex Serif", Georgia, serif;
  font-size: 1.15rem;
  color: {C["ink"]};
  margin: 0.2rem 0 0.55rem 0;
}}
.subtle {{
  color: {C["muted"]};
  font-size: 0.88rem;
}}
div[data-testid="stTabs"] button[role="tab"] {{
  font-weight: 500;
}}
</style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load four endpoint artifacts once per server process."""
    return predictor.load_artifacts()


@st.cache_data(show_spinner=False)
def load_candidates() -> pd.DataFrame:
    path = TAB / "Table4_candidate_master_60.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    keep = [
        "候选编号",
        "层级",
        "可电离脂质名称",
        "结构/SMILES",
        "pred_liver",
        "pred_selectivity",
        "pred_spleen",
        "pred_raw264",
        "TS",
        "与训练集最大Tanimoto",
        "电荷密度rho",
        "is_pareto_front",
        "rho在训练范围",
        "是否AI新设计脂质",
    ]
    cols = [c for c in keep if c in df.columns]
    return df[cols].copy()


@st.cache_data(show_spinner=False)
def load_vs_background(max_n: int = 2500) -> pd.DataFrame:
    path = TAB / "TableS22_virtual_screen_all.csv"
    if not path.exists():
        return pd.DataFrame()
    usecols = ["pred_liver", "pred_spleen", "pred_selectivity", "TS", "rho", "tanimoto_to_parent"]
    df = pd.read_csv(path, usecols=usecols)
    if len(df) > max_n:
        df = df.sample(max_n, random_state=20261209)
    return df


def mol_image(smiles: str, size=(320, 220)) -> Image.Image | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=size)


def metric_cards(row: pd.Series) -> None:
    domain = str(row.get("domain_status", ""))
    ts = row.get("TS", np.nan)
    cards = [
        ("Liver", f"{row['pred_liver']:+.3f}", C["navy"], "GPR-Matérn z"),
        ("Selectivity", f"{row['pred_selectivity']:+.3f}", C["teal"], "ExtraTrees z"),
        ("Spleen", f"{row['pred_spleen']:+.3f}", C["amber"], "Convex Stack z"),
        ("TS", f"{ts:+.3f}" if np.isfinite(ts) else "—", C["brick"], "multi-objective"),
    ]
    html = ['<div class="metric-grid">']
    for label, value, color, hint in cards:
        html.append(
            f"""
            <div class="metric-card" style="border-top: 3px solid {color};">
              <div class="label">{label}</div>
              <div class="value" style="color:{color};">{value}</div>
              <div class="hint">{hint}</div>
            </div>
            """
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Applicability domain:** `{domain}`")
    c2.markdown(f"**ρ ×10³:** `{1e3 * float(row['rho']):.3f}`" if np.isfinite(row.get("rho", np.nan)) else "**ρ:** —")
    ratio = row.get("liver_gpr_std_ratio", np.nan)
    c3.markdown(
        f"**Liver σ_post/σ_prior:** `{float(ratio):.3f}`" if np.isfinite(ratio) else "**Liver uncertainty:** —"
    )
    if "domain_reason" in row and pd.notna(row["domain_reason"]):
        st.caption(str(row["domain_reason"]))


def endpoint_bar(row: pd.Series) -> go.Figure:
    names = ["Liver", "Selectivity", "Spleen", "RAW264.7"]
    vals = [row["pred_liver"], row["pred_selectivity"], row["pred_spleen"], row["pred_raw264"]]
    colors = [C["navy"], C["teal"], C["amber"], "#7B2D8E"]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_hline(y=0, line_width=1, line_color=C["line"])
    fig.update_layout(
        height=340,
        margin=dict(l=30, r=20, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.65)",
        yaxis_title="Predicted phenotype (z)",
        font=dict(family="IBM Plex Sans", size=13, color=C["text"]),
        yaxis=dict(gridcolor=C["line"], zeroline=False),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    return fig


def organ_landscape(bg: pd.DataFrame, query: pd.Series | None = None, cands: pd.DataFrame | None = None) -> go.Figure:
    fig = go.Figure()
    if bg is not None and len(bg):
        fig.add_trace(
            go.Scattergl(
                x=bg["pred_liver"],
                y=bg["pred_spleen"],
                mode="markers",
                name="Virtual-screen AD cloud",
                marker=dict(size=5, color="rgba(13,59,102,0.12)", line=dict(width=0)),
                hoverinfo="skip",
            )
        )
    if cands is not None and len(cands):
        fig.add_trace(
            go.Scatter(
                x=cands["pred_liver"],
                y=cands["pred_spleen"],
                mode="markers",
                name="Part 6 candidates (n=60)",
                marker=dict(
                    size=9,
                    color=cands["TS"],
                    colorscale=[[0, "#EE964B"], [0.5, "#F7F7F7"], [1, "#0D3B66"]],
                    showscale=True,
                    colorbar=dict(title="TS", thickness=12, len=0.6),
                    line=dict(width=0.6, color="white"),
                ),
                text=cands.get("候选编号", None),
                customdata=np.column_stack(
                    [
                        cands.get("层级", pd.Series([""] * len(cands))),
                        cands["TS"],
                    ]
                ),
                hovertemplate="%{text}<br>tier=%{customdata[0]}<br>liver=%{x:.3f}<br>spleen=%{y:.3f}<br>TS=%{customdata[1]:.3f}<extra></extra>",
            )
        )
    if query is not None:
        fig.add_trace(
            go.Scatter(
                x=[query["pred_liver"]],
                y=[query["pred_spleen"]],
                mode="markers",
                name="Query",
                marker=dict(size=16, color=C["brick"], symbol="diamond", line=dict(width=1.5, color="white")),
                hovertemplate="Query<br>liver=%{x:.3f}<br>spleen=%{y:.3f}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_width=1, line_dash="dot", line_color=C["line"])
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color=C["line"])
    # high-spleen / low-liver quadrant tint via shape
    fig.add_shape(
        type="rect",
        x0=-3,
        x1=0,
        y0=0,
        y1=3,
        fillcolor="rgba(42,157,143,0.06)",
        line_width=0,
        layer="below",
    )
    fig.update_layout(
        height=460,
        margin=dict(l=40, r=20, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.72)",
        xaxis_title="Predicted liver (z)",
        yaxis_title="Predicted spleen (z)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        font=dict(family="IBM Plex Sans", size=13, color=C["text"]),
        xaxis=dict(gridcolor=C["line"], zeroline=False, range=[-2.2, 2.2]),
        yaxis=dict(gridcolor=C["line"], zeroline=False, range=[-2.0, 2.4]),
    )
    return fig


def rho_tanimoto_panel(cands: pd.DataFrame, query_rho: float | None = None) -> go.Figure:
    fig = go.Figure()
    if len(cands):
        fig.add_trace(
            go.Scatter(
                x=1e3 * cands["电荷密度rho"].astype(float),
                y=cands["与训练集最大Tanimoto"].astype(float),
                mode="markers",
                name="Candidates",
                marker=dict(size=9, color=C["navy"], opacity=0.75, line=dict(width=0.5, color="white")),
                text=cands.get("候选编号"),
                hovertemplate="%{text}<br>ρ×10³=%{x:.3f}<br>Tanimoto=%{y:.3f}<extra></extra>",
            )
        )
    fig.add_vrect(x0=1.4, x1=2.0, fillcolor="rgba(238,150,75,0.12)", line_width=0, annotation_text="Part5 liver ρ window", annotation_position="top left")
    fig.add_hline(y=0.50, line_dash="dot", line_color=C["brick"], annotation_text="near-domain 0.50")
    if query_rho is not None and np.isfinite(query_rho):
        fig.add_vline(x=1e3 * query_rho, line_color=C["teal"], line_width=2, annotation_text="query ρ")
    fig.update_layout(
        height=360,
        margin=dict(l=40, r=20, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.72)",
        xaxis_title="Charge density ρ (×10⁻³ Da⁻¹)",
        yaxis_title="Max Tanimoto to training set",
        font=dict(family="IBM Plex Sans", size=13, color=C["text"]),
        xaxis=dict(gridcolor=C["line"]),
        yaxis=dict(gridcolor=C["line"], range=[0, 1.02]),
        showlegend=False,
    )
    return fig


def run_predict(smiles_list: list[str]) -> pd.DataFrame:
    smiles_list = [s.strip() for s in smiles_list if str(s).strip()]
    if not smiles_list:
        return pd.DataFrame()
    arts = load_artifacts()
    with st.spinner("Running A1_RW four-endpoint inference…"):
        return predictor.predict(smiles_list, arts=arts)


def tab_predict(cands: pd.DataFrame, bg: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Single-structure prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">Input an ionizable-lipid SMILES under the fixed standard four-component formulation '
        "(IL/helper/Chol/PEG = 50/10/38.5/1.5, N/P = 6).</p>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        example_key = st.selectbox("Load example", ["(none)"] + list(EXAMPLE_SMILES.keys()))
        default = EXAMPLE_SMILES[example_key] if example_key in EXAMPLE_SMILES else ""
        smiles = st.text_area("Ionizable lipid SMILES", value=default, height=110)
        batch = st.file_uploader("Or upload CSV with a `smiles` column", type=["csv"])
        go_btn = st.button("Predict", type="primary", use_container_width=True)
    with right:
        st.markdown("**Structure preview**")
        preview = smiles.strip().splitlines()[0].strip() if smiles.strip() else ""
        img = mol_image(preview) if preview else None
        if img is not None:
            st.image(img, use_container_width=True)
        else:
            st.info("Enter a valid SMILES to preview the 2D structure.")

    rows = pd.DataFrame()
    if go_btn:
        if batch is not None:
            up = pd.read_csv(batch)
            if "smiles" not in up.columns:
                st.error("CSV must contain a `smiles` column.")
                return
            rows = run_predict(up["smiles"].astype(str).tolist())
        elif smiles.strip():
            rows = run_predict([s.strip() for s in smiles.splitlines() if s.strip()])
        else:
            st.warning("Provide a SMILES string or upload a CSV.")
            return

    if len(rows) == 0:
        return

    st.markdown('<div class="section-title">Prediction readout</div>', unsafe_allow_html=True)
    metric_cards(rows.iloc[0])
    c1, c2 = st.columns([1.05, 1], gap="large")
    with c1:
        st.plotly_chart(endpoint_bar(rows.iloc[0]), use_container_width=True)
    with c2:
        st.plotly_chart(organ_landscape(bg, query=rows.iloc[0], cands=cands if len(cands) else None), use_container_width=True)

    show_cols = [
        "smiles",
        "inchikey",
        "domain_status",
        "n_tert",
        "rho",
        "pred_liver",
        "pred_selectivity",
        "pred_spleen",
        "pred_raw264",
        "TS",
        "TS_LCB",
        "liver_gpr_std",
        "liver_gpr_std_ratio",
        "delta_spleen_minus_liver",
    ]
    st.dataframe(rows[[c for c in show_cols if c in rows.columns]], use_container_width=True, hide_index=True)
    st.download_button(
        "Download predictions CSV",
        rows.to_csv(index=False).encode("utf-8"),
        file_name="a1rw_predictions.csv",
        mime="text/csv",
    )


def tab_design() -> None:
    st.markdown('<div class="section-title">Mechanism-guided local redesign</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">Apply Part 5/6 SMARTS operators to a parent ionizable lipid, then score variants with the same A1_RW models.</p>',
        unsafe_allow_html=True,
    )
    parent = st.text_area("Parent SMILES", height=90, key="design_parent")
    ops = st.multiselect("Operators", list(RXNS.keys()), default=["OH_to_OMe", "Add_OH_tail", "Tail_C-2"])
    max_prod = st.slider("Max products per operator", 1, 8, 4)
    if st.button("Enumerate & predict", type="primary"):
        if not parent.strip() or Chem.MolFromSmiles(parent.strip()) is None:
            st.error("Parent SMILES is invalid.")
            return
        variants = []
        for op in ops:
            variants.extend(enumerate_operator(parent.strip(), op, max_prod=max_prod))
        if not variants:
            st.warning("No products generated for the selected operators.")
            return
        vdf = pd.DataFrame(variants)
        preds = run_predict(vdf["var_smiles"].tolist())
        parent_pred = run_predict([parent.strip()]).iloc[0]
        out = vdf.join(preds.drop(columns=["smiles"], errors="ignore"))
        out["delta_TS_vs_parent"] = out["TS"] - float(parent_pred["TS"])
        out = out.sort_values("TS", ascending=False).reset_index(drop=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Parent TS", f"{float(parent_pred['TS']):+.3f}")
        m2.metric("Variants", f"{len(out)}")
        m3.metric("Best variant TS", f"{float(out.iloc[0]['TS']):+.3f}")

        st.plotly_chart(
            go.Figure(
                data=[
                    go.Scatter(
                        x=out["pred_liver"],
                        y=out["pred_spleen"],
                        mode="markers+text",
                        text=out["operator"],
                        textposition="top center",
                        marker=dict(
                            size=11,
                            color=out["TS"],
                            colorscale=[[0, "#EE964B"], [1, "#0D3B66"]],
                            showscale=True,
                            colorbar=dict(title="TS"),
                            line=dict(width=0.6, color="white"),
                        ),
                        customdata=np.column_stack([out["TS"], out["tanimoto_to_parent"]]),
                        hovertemplate="%{text}<br>liver=%{x:.3f}<br>spleen=%{y:.3f}<br>TS=%{customdata[0]:.3f}<br>Tanimoto=%{customdata[1]:.3f}<extra></extra>",
                    ),
                    go.Scatter(
                        x=[parent_pred["pred_liver"]],
                        y=[parent_pred["pred_spleen"]],
                        mode="markers",
                        name="Parent",
                        marker=dict(size=15, color=C["brick"], symbol="diamond"),
                    ),
                ],
                layout=dict(
                    height=420,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(255,255,255,0.72)",
                    xaxis_title="Predicted liver (z)",
                    yaxis_title="Predicted spleen (z)",
                    font=dict(family="IBM Plex Sans", size=13, color=C["text"]),
                    margin=dict(l=40, r=20, t=20, b=40),
                ),
            ),
            use_container_width=True,
        )

        help_txt = "  ·  ".join(f"**{op}**: {OP_HELP.get(op, '')}" for op in ops)
        st.caption(help_txt)
        st.dataframe(
            out[
                [
                    c
                    for c in [
                        "operator",
                        "var_smiles",
                        "tanimoto_to_parent",
                        "domain_status",
                        "pred_liver",
                        "pred_selectivity",
                        "pred_spleen",
                        "TS",
                        "TS_LCB",
                        "delta_TS_vs_parent",
                    ]
                    if c in out.columns
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download designed variants",
            out.to_csv(index=False).encode("utf-8"),
            file_name="mechanism_variants.csv",
            mime="text/csv",
        )


def tab_landscape(cands: pd.DataFrame, bg: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Design landscape</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">Precomputed Part 6 shortlist (60 candidates) over the applicability-domain virtual-screen cloud.</p>',
        unsafe_allow_html=True,
    )
    if len(cands) == 0:
        st.warning("Candidate table not found.")
        return
    tiers = st.multiselect("Filter tiers", sorted(cands["层级"].dropna().unique()), default=sorted(cands["层级"].dropna().unique()))
    view = cands[cands["层级"].isin(tiers)].copy() if tiers else cands.copy()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.plotly_chart(organ_landscape(bg, cands=view), use_container_width=True)
    with c2:
        st.plotly_chart(rho_tanimoto_panel(view), use_container_width=True)

    st.dataframe(
        view.sort_values("TS", ascending=False),
        use_container_width=True,
        hide_index=True,
        height=360,
    )


def tab_about() -> None:
    st.markdown('<div class="section-title">Model card</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
**Representation:** `A1_RW` (Base + ρ + R + W)  
**Endpoints / models**
- Liver → GPR-Matérn (130-d, ±1.1526 z)
- Spleen–liver selectivity → ExtraTrees (130-d, ±1.2193 z)
- Spleen → Convex Stacking (130-d, ±1.4645 z)
- RAW264.7 → GPR-Matérn (93-d, ±1.7086 z)

**Scores**
- `TS = selectivity + spleen − max(liver, 0)`
- `TS_LCB = selectivity + spleen − max(liver + σ_liver, 0)`

**Fixed formulation for inference:** IL/helper/Chol/PEG = 50/10/38.5/1.5, N/P = 6.  
Helper/cholesterol/PEG identities are not free inputs because Part 1–2 showed they are collinear with library identity in the public in-vivo corpus; the production model is deliberately pure-structure.

Package path: `{PKG}`
"""
    )


def main() -> None:
    st.set_page_config(
        page_title="A1_RW LNP Design Tool",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()
    load_artifacts()
    cands = load_candidates()
    bg = load_vs_background()

    st.markdown(
        """
<div class="hero">
  <h1>A1_RW organ-selective LNP design</h1>
  <p>
    Prospective prediction for ionizable lipids under a fixed standard formulation.
    Four frozen endpoint models, multi-objective targeting scores, applicability-domain checks,
    and mechanism-guided local redesign — aligned with the Part 6 manuscript deliverable.
  </p>
  <div class="badge-row">
    <span class="badge">A1_RW 130-d / 93-d</span>
    <span class="badge">TS + TS_LCB</span>
    <span class="badge">GPR uncertainty</span>
    <span class="badge">SMARTS redesign</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4 = st.tabs(["Predict", "Mechanism design", "Landscape", "Model card"])
    with t1:
        tab_predict(cands, bg)
    with t2:
        tab_design()
    with t3:
        tab_landscape(cands, bg)
    with t4:
        tab_about()


if __name__ == "__main__":
    main()
