import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import warnings
warnings.filterwarnings("ignore")

def expit(x):
    return 1 / (1 + np.exp(-float(np.atleast_1d(x)[0])))

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CardioXplain · AI Diagnosis",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');
:root {
    --bg:#0a0e1a; --surface:#111827; --card:#161d2e; --border:#1e2d45;
    --accent:#e63946; --accent2:#457b9d; --positive:#2ec4b6;
    --warn:#f4a261; --text:#e8eaf0; --muted:#6b7a99;
}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:var(--bg)!important;color:var(--text)!important;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text)!important;}
.hero{background:linear-gradient(135deg,#0d1b2a 0%,#1a0a1a 50%,#0a1628 100%);border:1px solid var(--border);border-radius:16px;padding:32px 40px;margin-bottom:24px;position:relative;overflow:hidden;}
.hero::before{content:'';position:absolute;top:-60px;right:-60px;width:220px;height:220px;border-radius:50%;background:radial-gradient(circle,rgba(230,57,70,.18) 0%,transparent 70%);}
.hero h1{font-family:'DM Serif Display';font-size:2.4rem;margin:0 0 6px 0;background:linear-gradient(90deg,#e63946,#f4a261);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.hero p{color:var(--muted);font-size:1rem;margin:0;}
.metric-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px 20px;text-align:center;}
.metric-val{font-family:'DM Serif Display';font-size:2.2rem;color:var(--positive);}
.metric-lbl{font-size:.75rem;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);margin-top:4px;}
.sec-title{font-family:'DM Serif Display';font-size:1.35rem;color:var(--text);border-left:4px solid var(--accent);padding-left:12px;margin:22px 0 14px 0;}
.risk-high{background:rgba(230,57,70,.12);border:2px solid var(--accent);border-radius:12px;padding:20px;color:var(--accent);font-weight:700;font-size:1.1rem;text-align:center;}
.risk-low{background:rgba(46,196,182,.1);border:2px solid var(--positive);border-radius:12px;padding:20px;color:var(--positive);font-weight:700;font-size:1.1rem;text-align:center;}
.info-box{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 18px;margin-top:10px;font-size:.88rem;}
.stTabs [data-baseweb="tab-list"]{gap:6px;background:transparent;}
.stTabs [data-baseweb="tab"]{background:var(--card);border:1px solid var(--border);border-radius:8px;color:var(--muted);font-family:'DM Sans';font-size:.85rem;padding:8px 18px;}
.stTabs [aria-selected="true"]{background:var(--accent)!important;color:#fff!important;border-color:var(--accent)!important;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FEATURE METADATA
# ─────────────────────────────────────────────
FEATURE_LABELS = {
    "age":"Age","sex":"Sex (1=M,0=F)","cp":"Chest Pain Type",
    "trestbps":"Resting BP","chol":"Cholesterol","fbs":"Fasting Blood Sugar",
    "restecg":"Resting ECG","thalach":"Max Heart Rate","exang":"Exercise Angina",
    "oldpeak":"ST Depression","slope":"Slope of ST","ca":"Major Vessels","thal":"Thalassemia"
}
FEATURE_TOOLTIPS = {
    "age":"Age in years","sex":"1 = Male, 0 = Female",
    "cp":"0=Typical Angina, 1=Atypical, 2=Non-anginal, 3=Asymptomatic",
    "trestbps":"Resting blood pressure (mmHg)","chol":"Serum cholesterol (mg/dl)",
    "fbs":"Fasting blood sugar > 120 mg/dl (1=True)",
    "restecg":"0=Normal, 1=ST-T abnormality, 2=LV hypertrophy",
    "thalach":"Maximum heart rate achieved","exang":"Exercise-induced angina (1=Yes)",
    "oldpeak":"ST depression induced by exercise","slope":"Slope of peak ST segment (0,1,2)",
    "ca":"Number of major vessels (0–3)","thal":"0=Normal,1=Fixed defect,2=Normal,3=Reversible"
}

# ─────────────────────────────────────────────
# LOAD MODEL BUNDLE
# ─────────────────────────────────────────────
@st.cache_resource
def load_bundle():
    return joblib.load("model_bundle.pkl")

try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("❌ **model_bundle.pkl not found.**  Run `python train.py` first, then restart the app.")
    st.stop()

model         = bundle["model"]
scaler        = bundle["scaler"]
explainer     = bundle["explainer"]
shap_vals     = bundle["shap_vals"]
X_test        = bundle["X_test"]
y_test        = bundle["y_test"]
preds         = bundle["preds"]
proba         = bundle["proba"]
feature_names = bundle["feature_names"]
df            = bundle["df"]

# ─────────────────────────────────────────────
# SIDEBAR — Patient Inputs
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 Patient Parameters")
    st.markdown("*Adjust values for real-time prediction*")
    st.markdown("---")

    age      = st.slider("Age", 29, 77, 54)
    sex      = st.selectbox("Sex", ["Male (1)", "Female (0)"])
    cp       = st.selectbox("Chest Pain Type", ["Typical Angina (0)","Atypical (1)","Non-anginal (2)","Asymptomatic (3)"])
    trestbps = st.slider("Resting BP (mmHg)", 90, 200, 130)
    chol     = st.slider("Cholesterol (mg/dl)", 120, 570, 246)
    fbs      = st.selectbox("Fasting Blood Sugar > 120", ["No (0)","Yes (1)"])
    restecg  = st.selectbox("Resting ECG", ["Normal (0)","ST-T Abnormality (1)","LV Hypertrophy (2)"])
    thalach  = st.slider("Max Heart Rate", 70, 202, 150)
    exang    = st.selectbox("Exercise-Induced Angina", ["No (0)","Yes (1)"])
    oldpeak  = st.slider("ST Depression (Oldpeak)", 0.0, 6.2, 1.0, 0.1)
    slope    = st.selectbox("Slope of ST Segment", ["Upsloping (0)","Flat (1)","Downsloping (2)"])
    ca       = st.selectbox("Major Vessels (0–3)", [0,1,2,3])
    thal     = st.selectbox("Thalassemia", ["Normal (0)","Fixed Defect (1)","Normal (2)","Reversible (3)"])

    sex_v=int(sex.split("(")[1][0]); cp_v=int(cp.split("(")[1][0])
    fbs_v=int(fbs.split("(")[1][0]); restecg_v=int(restecg.split("(")[1][0])
    exang_v=int(exang.split("(")[1][0]); slope_v=int(slope.split("(")[1][0])
    thal_v=int(thal.split("(")[1][0])

    patient   = np.array([[age,sex_v,cp_v,trestbps,chol,fbs_v,restecg_v,thalach,exang_v,oldpeak,slope_v,ca,thal_v]])
    patient_s = scaler.transform(patient)
    pred_prob  = float(model.predict_proba(patient_s)[0][1])
    pred_class = int(pred_prob >= 0.5)

    st.markdown("---")
    st.markdown("**Live Prediction**")
    if pred_class == 1:
        st.markdown(f'<div class="risk-high">⚠️ High Risk<br><span style="font-size:2rem">{pred_prob*100:.1f}%</span><br><span style="font-size:.8rem;opacity:.8">probability of heart disease</span></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="risk-low">✅ Low Risk<br><span style="font-size:2rem">{pred_prob*100:.1f}%</span><br><span style="font-size:.8rem;opacity:.8">probability of heart disease</span></div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HERO + METRICS
# ─────────────────────────────────────────────
st.markdown('<div class="hero"><h1>🫀 CardioXplain</h1><p>Explainable AI · Heart Disease Risk Stratification · SHAP-powered Deep Diagnostics</p></div>', unsafe_allow_html=True)

c1,c2,c3,c4 = st.columns(4)
for col,val,lbl in zip([c1,c2,c3,c4],
    [bundle["acc"]*100, bundle["auc"]*100, bundle["cv"]*100, len(df)],
    ["Model Accuracy","AUC-ROC Score","5-Fold CV Accuracy","Training Samples"]):
    fmt = f"{val:.1f}%" if lbl != "Training Samples" else f"{int(val)}"
    col.markdown(f'<div class="metric-card"><div class="metric-val">{fmt}</div><div class="metric-lbl">{lbl}</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab_diag, tab_global, tab_perf, tab_data = st.tabs([
    "🔬 Diagnosis & Explanation",
    "🌐 Global SHAP Analysis",
    "📈 Model Performance",
    "🗂 Dataset Explorer"
])

# ══════════════════════════════════════════════
# TAB 1 — Diagnosis + Explanation  (MAIN)
# ══════════════════════════════════════════════
with tab_diag:
    shap_patient = explainer.shap_values(patient_s)[0]
    base_val     = explainer.expected_value
    sorted_idx   = np.argsort(np.abs(shap_patient))[::-1]

    # Row 1 — Gauge + SHAP waterfall
    col_gauge, col_shap = st.columns([1, 2])

    with col_gauge:
        st.markdown('<div class="sec-title">Risk Score</div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred_prob*100,
            number={"suffix":"%","font":{"size":52,"family":"DM Serif Display","color":"#e8eaf0"}},
            gauge={
                "axis":{"range":[0,100],"tickfont":{"color":"#6b7a99"},"tickwidth":1},
                "bar":{"color":"#e63946" if pred_class else "#2ec4b6","thickness":0.25},
                "bgcolor":"#161d2e","bordercolor":"#1e2d45",
                "steps":[{"range":[0,40],"color":"#0d2a1f"},{"range":[40,60],"color":"#2a2209"},{"range":[60,100],"color":"#2a0d0d"}],
                "threshold":{"line":{"color":"#f4a261","width":3},"value":50}
            },
            title={"text":"Heart Disease Probability","font":{"size":13,"color":"#6b7a99"}}
        ))
        fig_gauge.update_layout(paper_bgcolor='#161d2e',height=280,margin=dict(l=20,r=20,t=40,b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        base_pct = expit(base_val)*100
        st.markdown(f"""
<div class="info-box">
  <span style='color:var(--muted);font-size:.75rem;text-transform:uppercase;letter-spacing:.08em;'>Base Probability</span><br>
  <span style='font-family:DM Mono;'>{base_pct:.1f}%</span>
  <span style='color:var(--muted);'> → adjusted to </span>
  <span style='font-family:DM Mono;color:{"#e63946" if pred_class else "#2ec4b6"};font-weight:700;'>{pred_prob*100:.1f}%</span>
  <span style='color:var(--muted);'> by this patient's features</span>
</div>""", unsafe_allow_html=True)

    with col_shap:
        st.markdown('<div class="sec-title">Feature Contributions (SHAP)</div>', unsafe_allow_html=True)
        top_idx    = sorted_idx[:13]
        top_shap   = shap_patient[top_idx]
        top_labels = [FEATURE_LABELS[feature_names[i]] for i in top_idx]
        top_raw    = patient[0][top_idx]
        colors     = ["#e63946" if v > 0 else "#2ec4b6" for v in top_shap]

        fig_wf = go.Figure()
        fig_wf.add_trace(go.Bar(
            x=top_shap,
            y=[f"{l}  [{v:.1f}]" for l,v in zip(top_labels,top_raw)],
            orientation='h', marker_color=colors, marker_line_width=0,
            text=[f"{v:+.3f}" for v in top_shap],
            textposition='outside',
            textfont=dict(family='DM Mono',size=11,color='#e8eaf0')
        ))
        fig_wf.add_vline(x=0, line_color="#6b7a99", line_width=1)
        fig_wf.update_layout(
            paper_bgcolor='#161d2e',plot_bgcolor='#161d2e',
            font=dict(color='#e8eaf0',family='DM Sans'),
            height=380,
            xaxis=dict(title="← Lowers Risk  |  Raises Risk →",gridcolor='#1e2d45',zerolinecolor='#6b7a99'),
            yaxis=dict(gridcolor='#1e2d45',tickfont=dict(size=11)),
            margin=dict(l=10,r=60,t=10,b=40)
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    # Row 2 — Clinical interpretation
    st.markdown('<div class="sec-title">Clinical Interpretation</div>', unsafe_allow_html=True)
    col_risk, col_prot, col_summary = st.columns(3)

    risk_factors = [(feature_names[i],shap_patient[i],patient[0][i]) for i in sorted_idx if shap_patient[i]>0][:4]
    prot_factors = [(feature_names[i],shap_patient[i],patient[0][i]) for i in sorted_idx if shap_patient[i]<0][:4]

    with col_risk:
        st.markdown("**🔴 Risk-Increasing Factors**")
        if risk_factors:
            for feat,sv,rv in risk_factors:
                st.markdown(f'<div class="info-box" style="border-left:3px solid #e63946;margin-bottom:6px;"><b style="color:#e8eaf0">{FEATURE_LABELS[feat]}</b> = <code>{rv:.1f}</code><br><span style="font-family:DM Mono;color:#e63946;">+{sv:.3f} SHAP</span><br><span style="color:#6b7a99;font-size:.78rem">{FEATURE_TOOLTIPS[feat]}</span></div>', unsafe_allow_html=True)
        else:
            st.info("No risk-increasing features.")

    with col_prot:
        st.markdown("**🟢 Protective Factors**")
        if prot_factors:
            for feat,sv,rv in prot_factors:
                st.markdown(f'<div class="info-box" style="border-left:3px solid #2ec4b6;margin-bottom:6px;"><b style="color:#e8eaf0">{FEATURE_LABELS[feat]}</b> = <code>{rv:.1f}</code><br><span style="font-family:DM Mono;color:#2ec4b6;">{sv:.3f} SHAP</span><br><span style="color:#6b7a99;font-size:.78rem">{FEATURE_TOOLTIPS[feat]}</span></div>', unsafe_allow_html=True)
        else:
            st.info("No protective features.")

    with col_summary:
        st.markdown("**📋 Patient Summary**")
        rows = [("Age",f"{age} yrs"),("Sex","Male" if sex_v else "Female"),
                ("Chest Pain",["Typical","Atypical","Non-anginal","Asymptomatic"][cp_v]),
                ("Resting BP",f"{trestbps} mmHg"),("Cholesterol",f"{chol} mg/dl"),
                ("Max HR",f"{thalach} bpm"),("ST Depression",f"{oldpeak}"),
                ("Exercise Angina","Yes" if exang_v else "No")]
        tbl = "<table style='width:100%;font-size:.85rem;border-collapse:collapse;'>"
        for k,v in rows:
            tbl += f"<tr><td style='color:#6b7a99;padding:3px 8px;'>{k}</td><td style='color:#e8eaf0;font-family:DM Mono;padding:3px 8px;'>{v}</td></tr>"
        tbl += "</table>"
        st.markdown(f'<div class="info-box">{tbl}</div>', unsafe_allow_html=True)

    # Row 3 — Radar chart
    st.markdown('<div class="sec-title">Patient Profile vs Dataset Mean</div>', unsafe_allow_html=True)
    radar_feats  = ["age","trestbps","chol","thalach","oldpeak"]
    radar_labels = [FEATURE_LABELS[f] for f in radar_feats]
    p_vals = [float(patient[0][feature_names.index(f)]) for f in radar_feats]
    m_vals = [float(df[f].mean()) for f in radar_feats]
    norm   = lambda vals,feats: [(v-df[f].min())/(df[f].max()-df[f].min()+1e-9) for v,f in zip(vals,feats)]
    p_n, m_n = norm(p_vals,radar_feats), norm(m_vals,radar_feats)

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(r=p_n+[p_n[0]],theta=radar_labels+[radar_labels[0]],fill='toself',name="This Patient",line=dict(color='#e63946',width=2),fillcolor='rgba(230,57,70,0.12)'))
    fig_radar.add_trace(go.Scatterpolar(r=m_n+[m_n[0]],theta=radar_labels+[radar_labels[0]],fill='toself',name="Dataset Mean",line=dict(color='#457b9d',width=2),fillcolor='rgba(69,123,157,0.12)'))
    fig_radar.update_layout(
        polar=dict(bgcolor='#161d2e',
            radialaxis=dict(visible=True,range=[0,1],gridcolor='#1e2d45',tickfont=dict(color='#6b7a99')),
            angularaxis=dict(gridcolor='#1e2d45',tickfont=dict(color='#e8eaf0'))),
        paper_bgcolor='#161d2e',font=dict(color='#e8eaf0',family='DM Sans'),
        legend=dict(bgcolor='#111827',bordercolor='#1e2d45'),
        height=360,margin=dict(l=40,r=40,t=20,b=20)
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ══════════════════════════════════════════════
# TAB 2 — Global SHAP
# ══════════════════════════════════════════════
# ONLY showing the corrected critical section (rest of your code is already fine)

# ─────────────────────────────────────────────
# TAB 2 — Global SHAP
# ─────────────────────────────────────────────
with tab_global:
    st.markdown('<div class="sec-title">Global Feature Importance (Mean |SHAP|)</div>', unsafe_allow_html=True)
    mean_shap = np.abs(shap_vals).mean(axis=0)
    sorted_fi = np.argsort(mean_shap)[::-1]

    fig_global = go.Figure()
    fig_global.add_trace(go.Bar(
        x=mean_shap[sorted_fi],
        y=[FEATURE_LABELS[feature_names[i]] for i in sorted_fi],
        orientation='h',
        marker=dict(
            color=mean_shap[sorted_fi],
            colorscale=[[0,"#1e2d45"],[0.5,"#457b9d"],[1,"#e63946"]],
            showscale=True,
            colorbar=dict(title="Mean |SHAP|", tickfont=dict(color='#6b7a99'))
        ),
        text=[f"{v:.3f}" for v in mean_shap[sorted_fi]],
        textposition='outside'
    ))
    st.plotly_chart(fig_global, use_container_width=True)

    # ✅ FIXED BEESWARM
    st.markdown('<div class="sec-title">SHAP Beeswarm — All Test Patients</div>', unsafe_allow_html=True)
    fig_bee = go.Figure()
    X_test_df = X_test.copy()

    for i in sorted_fi:
        feat = feature_names[i]
        sv = shap_vals[:, i]
        fv = X_test_df[feat].values

        fv_norm = (fv - fv.min()) / (fv.max() - fv.min() + 1e-9)
        jitter = np.random.uniform(-0.05, 0.05, len(sv))

        fig_bee.add_trace(go.Scatter(
            x=sv + jitter,
            y=[FEATURE_LABELS[feat]] * len(sv),
            mode='markers',
            marker=dict(
                color=fv_norm,
                colorscale='RdBu_r',
                size=4,
                opacity=0.6,
                showscale=bool(i == sorted_fi[0]),  # ✅ FIX
                colorbar=dict(
                    title="Feature<br>Value",
                    x=1.02,
                    tickfont=dict(color='#6b7a99')
                )
            ),
            name=FEATURE_LABELS[feat],
            showlegend=False,
            hovertemplate=f"<b>{FEATURE_LABELS[feat]}</b><br>SHAP: %{{x:.3f}}<extra></extra>"
        ))

    fig_bee.update_layout(
        paper_bgcolor='#161d2e',
        plot_bgcolor='#161d2e',
        font=dict(color='#e8eaf0'),
        height=520,
        xaxis=dict(title="SHAP Value"),
        yaxis=dict(),
        margin=dict(l=10, r=80, t=20, b=40)
    )

    st.plotly_chart(fig_bee, use_container_width=True)


# ══════════════════════════════════════════════
# TAB 3 — Model Performance
# ══════════════════════════════════════════════
with tab_perf:
    st.markdown('<div class="sec-title">Model Performance</div>', unsafe_allow_html=True)
    col_roc,col_cm = st.columns(2)

    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=bundle["fpr"],y=bundle["tpr"],mode='lines',line=dict(color='#e63946',width=3),fill='tozeroy',fillcolor='rgba(230,57,70,0.07)',name=f'AUC = {bundle["auc"]:.3f}'))
        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',line=dict(color='#6b7a99',dash='dash'),name='Random'))
        fig_roc.update_layout(title=dict(text="ROC Curve",font=dict(family='DM Serif Display',size=18,color='#e8eaf0')),paper_bgcolor='#161d2e',plot_bgcolor='#161d2e',font=dict(color='#e8eaf0',family='DM Sans'),height=380,xaxis=dict(title="False Positive Rate",gridcolor='#1e2d45'),yaxis=dict(title="True Positive Rate",gridcolor='#1e2d45'),legend=dict(bgcolor='#111827',bordercolor='#1e2d45'),margin=dict(l=10,r=10,t=50,b=40))
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_cm:
        cm = bundle["cm"]
        fig_cm = go.Figure(go.Heatmap(z=cm,x=["Pred: No Disease","Pred: Disease"],y=["Actual: No Disease","Actual: Disease"],colorscale=[[0,"#0d1b2a"],[0.5,"#457b9d"],[1,"#e63946"]],text=cm.astype(str),texttemplate="%{text}",textfont=dict(size=26,family='DM Serif Display',color='#fff'),showscale=False))
        fig_cm.update_layout(title=dict(text="Confusion Matrix",font=dict(family='DM Serif Display',size=18,color='#e8eaf0')),paper_bgcolor='#161d2e',plot_bgcolor='#161d2e',font=dict(color='#e8eaf0',family='DM Sans'),height=380,margin=dict(l=10,r=10,t=50,b=40))
        st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown('<div class="sec-title">Classification Report</div>', unsafe_allow_html=True)
    from sklearn.metrics import classification_report
    report = classification_report(y_test,preds,output_dict=True)
    rep_df = pd.DataFrame(report).T.round(3)
    st.dataframe(rep_df.style.background_gradient(cmap="YlOrRd",subset=["precision","recall","f1-score"]),use_container_width=True)

    st.markdown('<div class="sec-title">Prediction Confidence Distribution</div>', unsafe_allow_html=True)
    y_test_arr = y_test.values
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(x=proba[y_test_arr==0],name='No Disease',marker_color='#2ec4b6',opacity=0.75,nbinsx=25))
    fig_dist.add_trace(go.Histogram(x=proba[y_test_arr==1],name='Disease',marker_color='#e63946',opacity=0.75,nbinsx=25))
    fig_dist.add_vline(x=0.5,line_dash="dash",line_color="#f4a261",annotation_text="Threshold (0.5)")
    fig_dist.update_layout(barmode='overlay',paper_bgcolor='#161d2e',plot_bgcolor='#161d2e',font=dict(color='#e8eaf0',family='DM Sans'),xaxis=dict(title="Predicted Probability",gridcolor='#1e2d45'),yaxis=dict(title="Count",gridcolor='#1e2d45'),legend=dict(bgcolor='#111827',bordercolor='#1e2d45'),height=320,margin=dict(l=10,r=10,t=20,b=40))
    st.plotly_chart(fig_dist, use_container_width=True)


# ══════════════════════════════════════════════
# TAB 4 — Dataset Explorer
# ══════════════════════════════════════════════
with tab_data:
    st.markdown('<div class="sec-title">Dataset Overview</div>', unsafe_allow_html=True)
    col_pie,col_age = st.columns(2)

    with col_pie:
        vc = df["target"].value_counts()
        fig_pie = go.Figure(go.Pie(labels=["No Disease","Disease"],values=vc.values,marker=dict(colors=["#2ec4b6","#e63946"],line=dict(color='#0a0e1a',width=3)),textfont=dict(family='DM Mono',size=13,color='#fff'),hole=0.45))
        fig_pie.update_layout(title=dict(text="Target Distribution",font=dict(family='DM Serif Display',size=17,color='#e8eaf0')),paper_bgcolor='#161d2e',font=dict(color='#e8eaf0'),height=300,legend=dict(bgcolor='#111827'),margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_age:
        fig_age = go.Figure()
        fig_age.add_trace(go.Histogram(x=df[df["target"]==0]["age"],name="No Disease",marker_color="#2ec4b6",opacity=0.7,nbinsx=20))
        fig_age.add_trace(go.Histogram(x=df[df["target"]==1]["age"],name="Disease",marker_color="#e63946",opacity=0.7,nbinsx=20))
        fig_age.update_layout(barmode='overlay',title=dict(text="Age Distribution by Outcome",font=dict(family='DM Serif Display',size=17,color='#e8eaf0')),paper_bgcolor='#161d2e',plot_bgcolor='#161d2e',font=dict(color='#e8eaf0',family='DM Sans'),xaxis=dict(title="Age",gridcolor='#1e2d45'),yaxis=dict(title="Count",gridcolor='#1e2d45'),legend=dict(bgcolor='#111827',bordercolor='#1e2d45'),height=300,margin=dict(l=10,r=10,t=50,b=40))
        st.plotly_chart(fig_age, use_container_width=True)

    st.markdown('<div class="sec-title">Feature Correlation Matrix</div>', unsafe_allow_html=True)
    corr = df.corr().round(2)
    labels = [FEATURE_LABELS.get(c,c) for c in corr.columns]
    fig_corr = go.Figure(go.Heatmap(z=corr.values,x=labels,y=labels,colorscale=[[0,"#2ec4b6"],[0.5,"#161d2e"],[1,"#e63946"]],zmid=0,text=corr.values.round(2),texttemplate="%{text}",textfont=dict(size=9,color='#e8eaf0'),showscale=True))
    fig_corr.update_layout(paper_bgcolor='#161d2e',plot_bgcolor='#161d2e',font=dict(color='#e8eaf0',family='DM Sans',size=10),height=500,margin=dict(l=10,r=10,t=20,b=40))
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown('<div class="sec-title">Feature Distributions by Outcome</div>', unsafe_allow_html=True)
    num_feats = ["age","trestbps","chol","thalach","oldpeak"]
    fig_box   = make_subplots(rows=1,cols=5,subplot_titles=[FEATURE_LABELS[f] for f in num_feats])
    for idx,feat in enumerate(num_feats,1):
        fig_box.add_trace(go.Box(y=df[df["target"]==0][feat],name="No Disease",marker_color="#2ec4b6",showlegend=(idx==1)),row=1,col=idx)
        fig_box.add_trace(go.Box(y=df[df["target"]==1][feat],name="Disease",marker_color="#e63946",showlegend=(idx==1)),row=1,col=idx)
    fig_box.update_layout(paper_bgcolor='#161d2e',plot_bgcolor='#161d2e',font=dict(color='#e8eaf0',family='DM Sans'),height=360,legend=dict(bgcolor='#111827',bordercolor='#1e2d45'),margin=dict(l=10,r=10,t=50,b=40))
    for ax in fig_box.layout:
        if ax.startswith("xaxis") or ax.startswith("yaxis"):
            fig_box.layout[ax].update(gridcolor='#1e2d45',zerolinecolor='#1e2d45')
    st.plotly_chart(fig_box, use_container_width=True)

    with st.expander("📋 View Raw Dataset"):
        st.dataframe(df,use_container_width=True,height=300)
        st.download_button("⬇ Download CSV",df.to_csv(index=False),"heart.csv","text/csv")
# ─────────────────────────────────────────────
# 🧾 SIMPLE EXPLANATION (NEW)
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# 🧾 SMART HUMAN EXPLANATION (NO LLM)
# ─────────────────────────────────────────────
st.markdown('<div class="sec-title">🧾 Easy Explanation</div>', unsafe_allow_html=True)

# Categorize impact strength
def impact_level(val):
    val = abs(val)
    if val > 0.15:
        return "strong"
    elif val > 0.05:
        return "moderate"
    else:
        return "slight"

# Interpret features in human terms
def interpret(feat, value, impact):
    direction = "increases" if impact > 0 else "helps reduce"

    if feat == "age":
        return f"Age ({int(value)} years) {direction} the risk"
    elif feat == "chol":
        return f"Cholesterol level ({int(value)}) is {'high' if value > 240 else 'acceptable'} and {direction} risk"
    elif feat == "trestbps":
        return f"Blood pressure ({int(value)} mmHg) is {'high' if value > 140 else 'normal'} and {direction} risk"
    elif feat == "thalach":
        return f"Maximum heart rate ({int(value)} bpm) is {'low' if value < 120 else 'good'} and {direction} risk"
    elif feat == "oldpeak":
        return f"ST depression ({value}) suggests {'cardiac stress' if value > 2 else 'low concern'} and {direction} risk"
    elif feat == "cp":
        return f"Chest pain type contributes to risk level"
    elif feat == "exang":
        return f"Exercise-induced angina {'increases concern' if value == 1 else 'is not present'}"
    else:
        return f"{FEATURE_LABELS[feat]} affects the prediction"

# Get top features
top_pos = [(feature_names[i], shap_patient[i], patient[0][i]) 
           for i in sorted_idx if shap_patient[i] > 0][:3]

top_neg = [(feature_names[i], shap_patient[i], patient[0][i]) 
           for i in sorted_idx if shap_patient[i] < 0][:3]

# 🧠 Build explanation
lines = []

# 1. Overall statement
if pred_class == 1:
    lines.append(f"⚠️ The analysis indicates a **higher risk of heart disease ({pred_prob*100:.1f}%)**.")
else:
    lines.append(f"✅ The analysis indicates a **lower risk of heart disease ({pred_prob*100:.1f}%)**.")

# 2. Main causes
if top_pos:
    lines.append("<br><b>🔴 Key factors increasing risk:</b>")
    for feat, shap_val, raw_val in top_pos:
        lines.append(
            f"- {interpret(feat, raw_val, shap_val)} "
            f"(<i>{impact_level(shap_val)} impact</i>)"
        )

# 3. Protective factors
if top_neg:
    lines.append("<br><b>🟢 Factors supporting better heart health:</b>")
    for feat, shap_val, raw_val in top_neg:
        lines.append(
            f"- {interpret(feat, raw_val, shap_val)} "
            f"(<i>{impact_level(shap_val)} impact</i>)"
        )

# 4. Final summary (smart reasoning)
if pred_class == 1:
    lines.append(
        "<br><b>📌 Summary:</b> The combination of these risk factors suggests "
        "that your heart is under some level of stress. It would be advisable "
        "to monitor your health and consult a medical professional."
    )
else:
    lines.append(
        "<br><b>📌 Summary:</b> Your parameters are generally within a healthy range. "
        "Maintaining your current lifestyle with regular checkups is recommended."
    )

# Display nicely
st.markdown(
    f'<div class="info-box" style="line-height:1.6;">{"<br>".join(lines)}</div>',
    unsafe_allow_html=True
)