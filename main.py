# ===============================
# ORIGINAL IMPORTS (UNCHANGED)
# ===============================
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# ===============================
# NEW IMPORTS (ADDITIONS ONLY)
# ===============================
import numpy as np
from graphviz import Digraph

# ===============================
# ORIGINAL APP SETUP (UNCHANGED)
# ===============================
st.set_page_config(page_title="PFAS–Methylation Model")

st.title("PFAS Exposure → DNA Methylation Predictor")

# -----------------------------
# 1. Load dataset
# -----------------------------
uploaded_file = st.file_uploader("Upload PFAS DMR dataset", type="csv")

if uploaded_file is None:
    st.stop()

df = pd.read_csv(uploaded_file)

st.write("Dataset preview:")
st.dataframe(df.head())

# -----------------------------
# 2. DEFINE COLUMNS (UNCHANGED)
# -----------------------------
feature_col = "pfas_exposure"
target_col = "meth.diff"

if feature_col not in df.columns or target_col not in df.columns:
    st.error("Column names do not match dataset.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

# -----------------------------
# 3. Clean data (UNCHANGED)
# -----------------------------
df_model = df[[feature_col, target_col]].dropna()

if df_model.shape[0] < 2:
    st.error("Not enough samples to train model.")
    st.stop()

X = df_model[[feature_col]]
y = df_model[target_col]

# -----------------------------
# 4. Train predictive model (UNCHANGED)
# -----------------------------
model = LinearRegression()
model.fit(X, y)

# -----------------------------
# 5. Interactive PFAS input (UNCHANGED)
# -----------------------------
st.subheader("Enter PFAS exposure value")

pfas_value = st.number_input(
    "PFAS exposure",
    value=float(X[feature_col].median())
)

# -----------------------------
# 6. Prediction (UNCHANGED)
# -----------------------------
if st.button("Predict methylation"):
    input_df = pd.DataFrame({feature_col: [pfas_value]})
    prediction = model.predict(input_df)[0]

    st.success(f"Predicted methylation value: {prediction:.4f}")

# -----------------------------
# 7. Model transparency (UNCHANGED)
# -----------------------------
with st.expander("Predictive model details"):
    st.write("Model type: Linear regression")
    st.write("Intercept:", model.intercept_)
    st.write("Slope (PFAS effect):", model.coef_[0])
    st.write("Training samples:", len(df_model))

# ======================================================
# ================== ADDITIONS START HERE =================
# ======================================================

st.divider()
st.header("Causal + Phenotypic Extension")

# -----------------------------
# 8. Predictive scaling across all CpGs (ADDITION)
# -----------------------------
df["predicted_meth_change"] = (
    df["meth.diff"] * (pfas_value / df["pfas_exposure"].mean())
)

# -----------------------------
# 9. Regulatory weighting using TSS distance (ADDITION)
# -----------------------------
if "dist_nearest_TSS" not in df.columns:
    st.error("Column 'dist_nearest_TSS' required for causal model.")
    st.stop()

df["regulatory_weight"] = 1 / (1 + df["dist_nearest_TSS"].abs())

# -----------------------------
# 10. Immune Activation Index (PHENOTYPE) (ADDITION)
# -----------------------------
df["immune_contribution"] = (
    df["predicted_meth_change"] * df["regulatory_weight"]
)

immune_activation_index = df["immune_contribution"].sum()

st.subheader("🧬 Immune Activation Index (Simulated Phenotype)")
st.metric("Immune Activation Index", round(immune_activation_index, 5))

st.caption(
    "This is a latent phenotype constructed from PFAS-induced methylation changes "
    "weighted by regulatory proximity to genes."
)

# -----------------------------
# 11. Proposed epigenetic interventions (ADDITION)
# -----------------------------
st.subheader("🛠 Proposed Epigenetic Interventions")

df["abs_effect"] = df["immune_contribution"].abs()

targets = (
    df.sort_values("abs_effect", ascending=False)
      .head(15)
      .copy()
)

targets["proposed_intervention"] = np.where(
    targets["immune_contribution"] > 0,
    "Decrease methylation",
    "Increase methylation"
)

st.dataframe(
    targets[
        [
            "location",
            "meth.diff",
            "dist_nearest_TSS",
            "immune_contribution",
            "proposed_intervention"
        ]
    ],
    use_container_width=True
)

# -----------------------------
# 12. Causal DAG visualization (ADDITION)
# -----------------------------
st.subheader("🔗 Causal DAG")

dag = Digraph()
dag.attr(rankdir="TB")

dag.node("PFAS", "PFAS Exposure")
dag.node("CpG", "CpG Methylation (DMRs)")
dag.node("Gene", "Gene Regulation\n(TSS-weighted)")
dag.node("Immune", "Immune Activation Index")

dag.edge("PFAS", "CpG")
dag.edge("CpG", "Gene")
dag.edge("Gene", "Immune")

st.graphviz_chart(dag)

# -----------------------------
# 13. Interpretation (ADDITION)
# -----------------------------
st.markdown("""
### Interpretation Summary

- **Predictive model**: estimates PFAS → methylation effects  
- **Causal DAG**: encodes assumed biological directionality  
- **Immune Activation Index**: simulated downstream phenotype  
- **Intervention table**: proposes CpGs whose methylation reversal
  could reduce immune activation

This framework generates *testable epigenetic hypotheses* without
claiming clinical causality.
""")
