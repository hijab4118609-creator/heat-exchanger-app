import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Crude Preheat Train Soft Sensor", layout="wide")
TARGET, FLOW, CP = "E05_Crude_Tube_T_Out_degC", "E01_Crude_Tube_m_kg_s", 2100.0
HOT = ["HeavyNaphtha", "Kero", "LightDiesel", "LVGO", "HeavyDiesel"]

def label(c):
    if c.startswith("Crude_"):
        return {"Crude_API": "Crude API gravity (°API)", "Crude_Chlorides": "Crude chlorides (dataset units)",
                "Crude_TAN": "Crude TAN (mg KOH/g)"}[c]
    p = c.split("_")
    who = "Crude" if "Crude" in c else f"{p[0]} {p[1]}"
    return f"{who} flow (kg/s)" if c.endswith("kg_s") else f"{who} inlet temperature (°C)"

@st.cache_resource
def train():
    d = pd.read_csv("data.csv.gz")
    feats = [c for c in d.columns if c not in ("Time_hr", TARGET)]
    n = int(0.8 * len(d))
    tr, te = d.iloc[:n], d.iloc[n:]
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(tr[feats], tr[TARGET])
    return model, feats, tr, te, model.predict(te[feats])

model, F, tr, te, pred = train()
y = te[TARGET].to_numpy(); res = y - pred
rmse = np.sqrt(mean_squared_error(y, pred))

# ---------- introduction ----------
st.title("Crude preheat train outlet temperature soft sensor")
st.write("Before entering the furnace, crude oil recovers heat from five hot product streams in exchangers "
         "E01 to E05. This tool predicts the crude temperature leaving E05 (the coil inlet temperature of the "
         "furnace) from inlet conditions only.")
st.markdown("**System boundary:** E01 to E05, from crude entering E01 to crude leaving E05. The furnace and "
            "distillation column are outside it.  \n**You can:** change operating conditions, get a live prediction "
            "and heat recovery estimate, compare against a plant reading, and inspect model diagnostics.")

# ---------- inputs ----------
st.sidebar.header("Process inputs")
st.sidebar.caption("Slider limits are the range of the training data.")
x = {}
groups = [("Crude feed", F[:5])] + [(f"E0{i} {h}", [f"E0{i}_{h}_Shell_T_In_degC", f"E0{i}_{h}_Shell_m_kg_s"])
                                    for i, h in enumerate(HOT, 1)]
for k, (title, cols) in enumerate(groups):
    with st.sidebar.expander(title, expanded=k == 0):
        for c in cols:
            x[c] = st.slider(label(c), float(tr[c].min()), float(tr[c].max()), float(tr[c].mean()), key=c)
X = pd.DataFrame([x])[F]
T_out = float(model.predict(X)[0])
duty = x[FLOW] * CP * (T_out - x["E01_Crude_Tube_T_In_degC"]) / 1e6

# ---------- prediction ----------
st.header("Live prediction")
a, b, c = st.columns(3)
a.metric("E05 crude outlet temperature", f"{T_out:.2f} °C")
b.metric("Total heat recovered", f"{duty:.2f} MW")
c.metric("Test-set RMSE", f"± {rmse:.2f} °C")
st.caption("Duty from Q = ṁ·Cp·ΔT with Cp = 2100 J/(kg·K). The model learns from steady operating data; "
           "combinations of inputs far from that data are less reliable.")

st.subheader("Compare with a plant reading")
meas = st.number_input("Measured E05 outlet temperature (°C), optional", value=None, step=0.1)
if meas is not None:
    gap = meas - T_out
    kw = x[FLOW] * CP * gap / 1e3
    st.write(f"Measured minus predicted: **{gap:+.2f} °C** ({kw:+.0f} kW).")
    if gap < -2 * rmse:
        st.warning("The train is recovering less heat than expected. If this persists over many readings, check for "
                   "fouling or a faulty sensor. The furnace must supply the shortfall.")
    elif gap > 2 * rmse:
        st.info("Reading is above the expected band. Check the instrument, or whether an exchanger was recently cleaned.")
    else:
        st.success("Within ±2 RMSE of expected behaviour.")

# ---------- analysis ----------
st.header("Engineering analysis")
t1, t2, t3, t4, t5 = st.tabs(["Sensitivity", "Feature importance", "Parity", "Residuals", "Model comparison"])

with t1:
    v = st.selectbox("Variable to sweep (others stay at your inputs)", F, format_func=label)
    s = np.linspace(tr[v].min(), tr[v].max(), 50)
    S = pd.concat([X] * 50, ignore_index=True); S[v] = s
    st.plotly_chart(px.line(x=s, y=model.predict(S), labels={"x": label(v), "y": "Predicted E05 outlet (°C)"}))
    st.write("Raising **crude flow** lowers the outlet temperature. More mass must be heated (higher ṁ·Cp), and "
             "although the tube-side film coefficient rises, NTU = UA/(ṁ·Cp) still falls. Raising a **hot stream "
             "temperature or flow** raises it, through a larger driving force (LMTD) or heat capacity rate. "
             "The lines are straight because the model is linear; the true ε-NTU relation is curved, so do not "
             "extrapolate beyond the slider range.")

coef = pd.Series(model[-1].coef_, index=[label(c) for c in F]).sort_values()
with t2:
    fig = px.bar(x=coef.values, y=coef.index, orientation="h",
                 labels={"x": "°C change per +1 standard deviation", "y": ""})
    st.plotly_chart(fig.update_layout(height=520))
    st.write("**Crude flow** dominates because it affects all five exchangers at once. Among hot streams, influence "
             "grows from E01 to E05: a gain made upstream is partly lost downstream, since warmer crude reduces the "
             "driving force in the next exchanger. **E05 heavy diesel** acts directly on the outlet, so nothing "
             "damps it. API, chlorides and TAN show near-zero effect here: Cp is constant in this dataset, so "
             "crude quality has no visible route to temperature. In a real plant these can affect fouling over "
             "longer periods.")

with t3:
    fig = px.scatter(x=y, y=pred, opacity=0.25, labels={"x": "Actual (°C)", "y": "Predicted (°C)"})
    fig.add_trace(go.Scatter(x=[y.min(), y.max()], y=[y.min(), y.max()], mode="lines", name="Ideal"))
    st.plotly_chart(fig)
    st.write(f"Test R² = {r2_score(y, pred):.4f}, RMSE = {rmse:.3f} °C, MAE = {mean_absolute_error(y, pred):.3f} °C. "
             f"At 100 kg/s, one RMSE is about {100*CP*rmse/1e3:.0f} kW of furnace duty. The test set is the last "
             "20% of hours, so these scores reflect prediction of later operation.")

with t4:
    st.plotly_chart(px.scatter(x=te.Time_hr, y=res, opacity=0.25, labels={"x": "Time (h)", "y": "Residual (°C)"}))
    st.plotly_chart(px.histogram(x=res, nbins=60, labels={"x": "Residual (°C)"}))
    slope = np.polyfit(te.Time_hr, res, 1)[0] * 1000
    st.write(f"Mean residual is {res.mean():+.3f} °C and its trend over the test period is {slope:+.4f} °C per "
             "1000 h. A sustained negative trend would indicate growing fouling resistance, which lowers U. "
             "A flat, centred band means no clear fouling drift is visible in this period.")

with t5:
    m = pd.read_csv("model_comparison.csv")
    st.dataframe(m[["Model", "Train R2", "Test R2", "Test RMSE (C)", "Test MAE (C)", "Max |err| (C)"]], hide_index=True)
    st.write("Tuned polynomial regression improves RMSE by only about 0.03%, so the simpler linear model is deployed. "
             "Over this narrow operating window the heat balance is nearly linear. Tree models do worse because they "
             "approximate a smooth trend with steps and cannot extrapolate. The similar error across the best models "
             "suggests the remainder is mostly noise in the data.")
