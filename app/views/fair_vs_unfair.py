"""upgrade-10: the same patient through the unfair model and the fair FairCKD model, side by side."""
import plotly.graph_objects as go
from common import gauge, np, page_header, page_setup, pd, sidebar, st
from fairckd import proposed as P
from fairckd.explain import probability_contributions

page_setup("Fair vs unfair", "⚖️")
page_header("Fair vs unfair model", "Same patient, two models",
            "The unfair model is XGBoost trained without any mitigation and one threshold for everybody. FairCKD is "
            "an Optuna-tuned XGBoost trained with Reweighing and a fixed, group-specific threshold that gives every "
            "group the same CKD detection rate.")
cfg = sidebar()
if not cfg:
    st.stop()
spec, fs, at, X, y, A = cfg
if spec.key == "custom":
    st.info("This page uses the saved models of the UCI and NHANES datasets. Choose one of them in the sidebar.")
    st.stop()


@st.cache_resource(show_spinner="Loading the two models (first time for a setting: training, up to a minute)…")
def models(key, fs, at):
    out = {}
    for k in ("unfair", "fair"):
        out[k] = P.load_bundle(spec, fs, at, k) or P.train_bundle(spec, fs, at, k, n_trials=15)
    return out


B = models(spec.key, fs, at)
b0 = B["fair"]
groups = b0["groups"]
numeric = [f for f in b0["features"] if f not in b0["binary"]]
binary = [f for f in b0["features"] if f in b0["binary"]]
ex = b0["examples"]

c = st.columns([1, 1, 2])
start = c[0].radio("Start from", ["typical CKD patient", "typical healthy patient"], horizontal=False)
base = ex["ckd" if start.startswith("typical CKD") else "healthy"]
with st.form("fvu"):
    vals = {}
    cols = st.columns(4)
    for i, f in enumerate(numeric):
        lo, hi = float(b0["mins"][f]), float(b0["maxs"][f])
        v0 = base[f] if not np.isnan(base[f]) else b0["medians"][f]
        vals[f] = cols[i % 4].number_input(spec.label(f), lo, hi, float(min(max(v0, lo), hi)), key=f"fv_{start}_{f}")
    if binary:
        cols = st.columns(4)
        for i, f in enumerate(binary):
            opt = ("Male", "Female") if f == "female" else ("No", "Yes")
            vals[f] = float(opt.index(cols[i % 4].selectbox(spec.label(f), opt, index=int(round(base[f] or 0)),
                                                            key=f"fb_{start}_{f}")))
    inferred = P.infer_group(at, vals)
    g = st.selectbox(f"Patient group ({at})", groups, index=groups.index(inferred) if inferred in groups else 0,
                     help="Filled in from age / sex where possible; otherwise choose it.")
    go_ = st.form_submit_button("Compare the two models", type="primary")

if go_:
    res = {k: P.predict_ext(b, vals, group=g) for k, b in B.items()}
    if res["unfair"]["ckd"] != res["fair"]["ckd"]:
        st.warning(f"The two models **disagree** for this patient. The fair model uses the threshold of group "
                   f"**{g}** ({100 * res['fair']['threshold']:.1f}% instead of {100 * res['unfair']['threshold']:.1f}%).")
    else:
        st.success("Both models reach the same decision for this patient.")
    cols = st.columns(2, gap="large")
    for col, (k, title) in zip(cols, [("unfair", "Unfair model"), ("fair", "Fair model (FairCKD)")]):
        r = res[k]
        with col:
            st.subheader(title)
            st.markdown(f"**{100 * r['probability']:.1f}%** estimated CKD probability → "
                        f"**{'CKD likely' if r['ckd'] else 'CKD unlikely'}**  \n"
                        f"Threshold {100 * r['threshold']:.1f}% · {r['model']}")
            st.plotly_chart(gauge(r["probability"], r["threshold"]), width="stretch", theme=None, key=f"g_{k}")
            ct, p0, p1 = probability_contributions(r["shap"], top=8)
            d = ct[::-1]
            fig = go.Figure(go.Bar(x=d["Contribution (pp)"], y=d.Feature, orientation="h",
                                   marker_color=["#9F1D35" if v > 0 else "#0F766E" for v in d["Contribution (pp)"]],
                                   text=[f"{v:+.1f}" for v in d["Contribution (pp)"]], textposition="auto"))
            fig.update_layout(title="Why? (SHAP, percentage points)", height=32 * len(d) + 120,
                              margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, width="stretch", theme=None, key=f"s_{k}")
    thr = b0.get("group_thresholds") or {}
    if thr:
        st.markdown("**FairCKD thresholds per group** (learned on out-of-fold training scores)")
        st.dataframe(pd.DataFrame({"Group": list(thr), "Threshold (%)": [round(100 * v, 1) for v in thr.values()]}),
                     hide_index=True)
st.caption("Research prototype, not a medical device. Results must be confirmed by a clinician.")
