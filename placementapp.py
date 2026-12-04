import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Placement Insights", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------- theme
PALETTE = ["#6366f1", "#2dd4bf", "#f59e0b", "#f43f5e", "#38bdf8", "#a78bfa"]
STATUS_COLORS = {"Placed": "#2dd4bf", "Not Placed": "#f43f5e"}

_tpl = go.layout.Template(pio.templates["plotly_dark"])
_tpl.layout.update(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
    font=dict(color="#e2e8f0"), hoverlabel=dict(bgcolor="#1e293b"),
    xaxis=dict(gridcolor="rgba(148,163,184,.15)", zerolinecolor="rgba(148,163,184,.25)"),
    yaxis=dict(gridcolor="rgba(148,163,184,.15)", zerolinecolor="rgba(148,163,184,.25)"),
)
pio.templates["placement_dark"] = _tpl
px.defaults.template = "placement_dark"
px.defaults.color_discrete_sequence = PALETTE

_v = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

st.markdown("""<style>
:root{--line:rgba(148,163,184,.18);--muted:#94a3b8;--accent:#6366f1;--teal:#2dd4bf;}
.stApp{background:radial-gradient(1100px 560px at 8% -8%,rgba(99,102,241,.20),transparent 60%),
 radial-gradient(900px 480px at 100% 0%,rgba(45,212,191,.12),transparent 55%),#0b1020 !important;color:#e2e8f0;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:#0e1427 !important;border-right:1px solid var(--line);}
h1,h2,h3,h4{color:#f8fafc !important;letter-spacing:-.01em;}
p,label,li,span{color:#cbd5e1;}
.block-container{padding-top:1.4rem;padding-bottom:2.5rem;}
[data-testid="stMetric"]{background:linear-gradient(145deg,#141d38,#101830);border:1px solid var(--line);
 padding:16px 18px;border-radius:16px;transition:transform .2s,border-color .2s,box-shadow .2s;}
[data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:var(--accent);box-shadow:0 8px 24px rgba(99,102,241,.28);}
[data-testid="stMetricLabel"] p{color:var(--muted) !important;}
[data-testid="stMetricValue"]{color:#f8fafc !important;}
.stTabs [data-baseweb="tab-list"]{gap:6px;}
.stTabs [data-baseweb="tab"]{background:#121a30;border-radius:10px 10px 0 0;padding:8px 18px;}
.stTabs [aria-selected="true"]{background:#18223f;color:var(--teal) !important;}
.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid var(--line);
 background:linear-gradient(90deg,#6366f1,#8b5cf6);color:#fff;font-weight:600;transition:transform .15s,box-shadow .15s;}
.stButton>button:hover,.stFormSubmitButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);
 box-shadow:0 8px 20px rgba(99,102,241,.4);color:#fff;border-color:transparent;}
.hero{background:linear-gradient(120deg,rgba(99,102,241,.35),rgba(45,212,191,.18));border:1px solid var(--line);
 border-radius:20px;padding:26px 30px;margin-bottom:18px;}
.hero h1{margin:0 0 4px 0;font-size:2rem;}
.hero p{margin:0;color:#cbd5e1;font-size:1.02rem;}
.verdict{border-radius:16px;padding:16px 20px;border:1px solid var(--line);margin-bottom:10px;}
.verdict h3{margin:0 0 4px 0;}
.verdict p{margin:0;}
div[data-testid="stExpander"]{background:#121a30;border:1px solid var(--line);border-radius:14px;}
</style>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- data
DATA_DIR = Path(__file__).parent
STUDENT_FILE = DATA_DIR / "githubplacement.csv"
COMPANY_FILE = DATA_DIR / "companies.csv"

if not STUDENT_FILE.exists():
    st.error(f"Dataset not found: {STUDENT_FILE.name}. Place it in the same folder as this app.")
    st.stop()

@st.cache_data
def load_students():
    df = pd.read_csv(STUDENT_FILE)
    df.columns = df.columns.str.strip()
    df["Placement_Status"] = df["Placement_Status"].astype(str).str.strip().str.title()
    df["Package_LPA"] = pd.to_numeric(df["Package_LPA"], errors="coerce").fillna(0)
    return df

students = load_students()
required = {
    "Student_ID", "Age", "Gender", "State", "Branch", "College_Tier", "CGPA",
    "Attendance_Percentage", "DSA_Problems_Solved", "Aptitude_Score",
    "Communication_Score", "Projects_Count", "Internships_Count",
    "Certifications_Count", "Open_Source_Contributions", "GitHub_Contributions",
    "LinkedIn_Activity_Score", "Hackathons_Participated",
    "Competitive_Programming_Rating", "Study_Hours_Per_Week",
    "Soft_Skills_Score", "Leadership_Experience", "Extracurricular_Activities",
    "Placement_Status", "Package_LPA"
}
missing = required - set(students.columns)
if missing:
    st.error(f"The CSV is missing expected columns: {', '.join(sorted(missing))}")
    st.stop()

company_cols = ["Company", "Visit_Date", "Role", "Students_Placed", "Interns_Taken", "Stipend_INR", "Package_LPA", "Questions", "Notes"]
if COMPANY_FILE.exists():
    companies = pd.read_csv(COMPANY_FILE)
else:
    companies = pd.DataFrame(columns=company_cols)
    companies.to_csv(COMPANY_FILE, index=False)
for col in company_cols:
    if col not in companies.columns:
        companies[col] = pd.Series(dtype="object")
companies = companies[company_cols]

def save_companies(df):
    df.to_csv(COMPANY_FILE, index=False)

# ---------------------------------------------------------------- helpers
def plot(fig, height=None):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, **STRETCH)

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def rate_by(df, col):
    return df.groupby(col)["Placement_Status"].apply(
        lambda s: (s == "Placed").mean() * 100
    ).reset_index(name="Placement rate (%)").sort_values("Placement rate (%)", ascending=False)

def get_data():
    branches = sorted(students["Branch"].dropna().unique().tolist())
    tiers = sorted(students["College_Tier"].dropna().unique().tolist())
    selected_branches = st.sidebar.multiselect("Engineering branch", branches, default=branches)
    selected_tiers = st.sidebar.multiselect("College tier", tiers, default=tiers)
    status_filter = st.sidebar.selectbox("Placement status", ["All", "Placed", "Not Placed"])
    df = students.copy()
    if selected_branches:
        df = df[df["Branch"].isin(selected_branches)]
    if selected_tiers:
        df = df[df["College_Tier"].isin(selected_tiers)]
    if status_filter != "All":
        df = df[df["Placement_Status"] == status_filter]
    if df.empty:
        st.warning("No students match the current filters. Adjust the filters in the sidebar.")
        st.stop()
    return df

def metric_row(df):
    total = len(df)
    placed = (df["Placement_Status"] == "Placed").sum()
    rate = placed / total * 100 if total else 0
    sal = df.loc[(df["Placement_Status"] == "Placed") & (df["Package_LPA"] > 0), "Package_LPA"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{total:,}")
    c2.metric("Placement rate", f"{rate:.1f}%")
    c3.metric("Average package", f"{sal.mean():.2f} LPA" if len(sal) else "N/A")
    c4.metric("Highest package", f"{sal.max():.2f} LPA" if len(sal) else "N/A")

SCORE_FIELDS = {
    "CGPA": "CGPA",
    "Attendance (%)": "Attendance_Percentage",
    "Aptitude score": "Aptitude_Score",
    "Communication score": "Communication_Score",
    "Soft skills score": "Soft_Skills_Score",
    "DSA problems solved": "DSA_Problems_Solved",
    "GitHub contributions": "GitHub_Contributions",
    "Study hours/week": "Study_Hours_Per_Week",
}
NUM_FEATURES = [
    "Age", "CGPA", "Attendance_Percentage", "DSA_Problems_Solved",
    "Aptitude_Score", "Communication_Score", "Projects_Count",
    "Internships_Count", "Certifications_Count", "Open_Source_Contributions",
    "GitHub_Contributions", "LinkedIn_Activity_Score", "Hackathons_Participated",
    "Competitive_Programming_Rating", "Study_Hours_Per_Week",
    "Soft_Skills_Score", "Extracurricular_Activities"
]
CAT_FEATURES = ["Gender", "State", "Branch", "College_Tier", "Leadership_Experience"]
MODEL_FEATURES = NUM_FEATURES + CAT_FEATURES
FEATURE_LABELS = {
    "Age": "Age", "CGPA": "CGPA", "Attendance_Percentage": "Attendance",
    "DSA_Problems_Solved": "DSA problems solved", "Aptitude_Score": "Aptitude",
    "Communication_Score": "Communication", "Projects_Count": "Projects",
    "Internships_Count": "Internships", "Certifications_Count": "Certifications",
    "Open_Source_Contributions": "Open-source contributions",
    "GitHub_Contributions": "GitHub contributions",
    "LinkedIn_Activity_Score": "LinkedIn activity",
    "Hackathons_Participated": "Hackathons",
    "Competitive_Programming_Rating": "Competitive programming rating",
    "Study_Hours_Per_Week": "Study hours/week", "Soft_Skills_Score": "Soft skills",
    "Extracurricular_Activities": "Extracurricular activities",
    "Gender": "Gender", "State": "State", "Branch": "Engineering branch",
    "College_Tier": "College tier", "Leadership_Experience": "Leadership experience"
}

# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("# 🎓 Placement Insights")
st.sidebar.caption("Analyze • Predict • Plan")
page = st.sidebar.radio("Navigation", [
    "Overview", "Student Analysis", "Placement Analysis", "ML Prediction",
    "Employability Analysis", "Company & Internship Records", "About Project"
])
st.sidebar.divider()

# ================================================================ Overview
if page == "Overview":
    hero("Placement Insights 👋", "Explore engineering branches, student skills and campus placement outcomes.")
    st.sidebar.caption("Dashboard results are based on the supplied engineering placement dataset.")
    data = get_data()
    metric_row(data)
    a, b = st.columns(2)
    with a:
        counts = data["Placement_Status"].value_counts().rename_axis("Status").reset_index(name="Students")
        fig = px.pie(counts, names="Status", values="Students", hole=0.55, color="Status",
                     color_discrete_map=STATUS_COLORS, title="Placement status")
        fig.update_traces(textinfo="percent+label")
        plot(fig)
    with b:
        plot(px.bar(rate_by(data, "Branch"), x="Branch", y="Placement rate (%)",
                    text_auto=".1f", title="Placement rate by engineering branch"))
    c, d = st.columns(2)
    with c:
        placed = data[(data["Placement_Status"] == "Placed") & (data["Package_LPA"] > 0)]
        if len(placed):
            plot(px.histogram(placed, x="Package_LPA", nbins=20,
                              title="Package distribution (placed students)",
                              labels={"Package_LPA": "Package (LPA)"}))
        else:
            st.info("No package data available in this selection.")
    with d:
        avg = data.groupby("Placement_Status")[["CGPA", "Attendance_Percentage", "Aptitude_Score",
                                                "Communication_Score", "Soft_Skills_Score"]].mean().reset_index()
        avg = avg.melt(id_vars="Placement_Status", var_name="Metric", value_name="Average score")
        plot(px.bar(avg, x="Metric", y="Average score", color="Placement_Status", barmode="group",
                    color_discrete_map=STATUS_COLORS, text_auto=".1f",
                    title="Average student scores: placed vs not placed"))
    st.subheader("Latest company visits")
    if len(companies):
        st.dataframe(companies.sort_values("Visit_Date", ascending=False).head(5), hide_index=True, **STRETCH)
    else:
        st.info("No company visit records have been added yet.")

# ================================================================ Student Analysis
elif page == "Student Analysis":
    hero("📚 Student Analysis", "Explore academic performance, engineering branches and student records.")
    data = get_data()
    metric_row(data)
    t1, t2, t3 = st.tabs(["Distributions", "Relationships", "Records"])
    with t1:
        label = st.selectbox("Student metric to explore", list(SCORE_FIELDS))
        col = SCORE_FIELDS[label]
        a, b = st.columns(2)
        with a:
            plot(px.histogram(data, x=col, color="Placement_Status", nbins=20, barmode="overlay",
                              opacity=0.75, color_discrete_map=STATUS_COLORS,
                              title=f"{label} and placement"))
        with b:
            plot(px.box(data, x="Placement_Status", y=col, color="Placement_Status", points="outliers",
                        color_discrete_map=STATUS_COLORS, title=f"{label} by placement status"))
        c, d = st.columns(2)
        with c:
            counts = data["Branch"].value_counts().rename_axis("Branch").reset_index(name="Students")
            plot(px.bar(counts, x="Branch", y="Students", text_auto=True, title="Students by engineering branch"))
        with d:
            plot(px.bar(rate_by(data, "College_Tier"), x="College_Tier", y="Placement rate (%)",
                        text_auto=".1f", title="Placement rate by college tier"))
    with t2:
        x, y = st.columns(2)
        x_options = list(SCORE_FIELDS)
        xl = x.selectbox("X axis", x_options, index=0)
        yl = y.selectbox("Y axis", x_options, index=2)
        plot(px.scatter(data, x=SCORE_FIELDS[xl], y=SCORE_FIELDS[yl], color="Placement_Status",
                        color_discrete_map=STATUS_COLORS, hover_data=["Branch", "College_Tier", "CGPA"],
                        labels={SCORE_FIELDS[xl]: xl, SCORE_FIELDS[yl]: yl},
                        title=f"{xl} vs {yl}"), height=430)
        corr_cols = list(SCORE_FIELDS.values())
        corr = data[corr_cols].corr(numeric_only=True).round(2)
        corr.index = corr.columns = [k for k, v in SCORE_FIELDS.items() if v in corr.columns]
        plot(px.imshow(corr, text_auto=True, color_continuous_scale="Tealgrn", zmin=-1, zmax=1,
                       title="Correlation between student metrics"), height=440)
    with t3:
        st.dataframe(data, hide_index=True, **STRETCH)
        st.download_button("⬇️ Download filtered records", data.to_csv(index=False).encode("utf-8"),
                           "filtered_students.csv", "text/csv")

# ================================================================ Placement Analysis
elif page == "Placement Analysis":
    hero("📈 Placement Analysis", "Compare placement rates and salary packages across engineering branches.")
    data = get_data()
    metric_row(data)
    placed = data[(data["Placement_Status"] == "Placed") & (data["Package_LPA"] > 0)].copy()
    a, b = st.columns(2)
    with a:
        plot(px.bar(rate_by(data, "Branch"), x="Branch", y="Placement rate (%)",
                    text_auto=".1f", title="Placement rate by engineering branch"))
    with b:
        if len(placed):
            branch_salary = placed.groupby("Branch")["Package_LPA"].mean().reset_index()
            plot(px.bar(branch_salary, x="Branch", y="Package_LPA", text_auto=".2f",
                        title="Average package by engineering branch",
                        labels={"Package_LPA": "Average package (LPA)"}))
        else:
            st.info("Salary data is unavailable for the selected records.")
    c, d = st.columns(2)
    with c:
        if len(placed):
            plot(px.box(placed, x="Branch", y="Package_LPA", color="Branch",
                        title="Package distribution by branch",
                        labels={"Package_LPA": "Package (LPA)"}))
        else:
            st.info("Package data is unavailable for this selection.")
    with d:
        plot(px.bar(rate_by(data, "College_Tier"), x="College_Tier", y="Placement rate (%)",
                    text_auto=".1f", title="Placement rate by college tier"))
    with st.expander("Placed student records"):
        st.dataframe(placed, hide_index=True, **STRETCH)

# ================================================================ ML Prediction
elif page == "ML Prediction":
    def build_pipeline():
        pre = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), NUM_FEATURES),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_FEATURES),
        ])
        return Pipeline([
            ("pre", pre),
            ("model", RandomForestClassifier(n_estimators=250, max_depth=12, min_samples_leaf=3,
                                             class_weight="balanced", random_state=42, n_jobs=-1))
        ])

    @st.cache_resource(show_spinner="Training the placement prediction model…")
    def train_model(data):
        X = data[MODEL_FEATURES].copy()
        y = data["Placement_Status"]
        classes = sorted(y.unique())
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        evaluation_model = build_pipeline().fit(Xtr, ytr)
        pred = evaluation_model.predict(Xte)
        metrics = {
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred, pos_label="Placed", zero_division=0),
            "Recall": recall_score(yte, pred, pos_label="Placed", zero_division=0),
            "F1 score": f1_score(yte, pred, pos_label="Placed", zero_division=0),
        }
        cm = confusion_matrix(yte, pred, labels=classes)
        final_model = build_pipeline().fit(X, y)
        names = final_model.named_steps["pre"].get_feature_names_out()
        importances = final_model.named_steps["model"].feature_importances_
        grouped = {}
        for name, value in zip(names, importances):
            raw_name = name.split("__", 1)[1]
            base = next((c for c in CAT_FEATURES if raw_name.startswith(c + "_")), raw_name)
            grouped[base] = grouped.get(base, 0) + value
        importance = pd.Series(grouped).rename(index=FEATURE_LABELS).sort_values()
        return final_model, metrics, cm, classes, importance

    def placement_probability(model, profile):
        probabilities = model.predict_proba(pd.DataFrame([profile]))[0]
        return float(probabilities[list(model.classes_).index("Placed")])

    hero("🤖 Placement Prediction", "Enter a student's academic and skill profile to estimate placement probability.")
    model, metrics, cm, classes, importance = train_model(students)
    with st.container(border=True):
        st.markdown("#### Student profile")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", min_value=17, max_value=35, value=21)
        gender = c2.selectbox("Gender", sorted(students["Gender"].dropna().unique()))
        branch = c3.selectbox("Engineering branch", sorted(students["Branch"].dropna().unique()))
        c4, c5, c6 = st.columns(3)
        state = c4.selectbox("State", sorted(students["State"].dropna().unique()))
        tier = c5.selectbox("College tier", sorted(students["College_Tier"].dropna().unique()))
        leadership = c6.selectbox("Leadership experience", sorted(students["Leadership_Experience"].dropna().unique()))
        st.markdown("#### Academics and skills")
        a, b, c = st.columns(3)
        cgpa = a.slider("CGPA", 0.0, 10.0, float(students["CGPA"].median()), 0.1)
        attendance = b.slider("Attendance (%)", 0.0, 100.0, float(students["Attendance_Percentage"].median()), 1.0)
        aptitude = c.slider("Aptitude score", 0, 100, int(students["Aptitude_Score"].median()))
        a, b, c = st.columns(3)
        communication = a.slider("Communication score", 0, 100, int(students["Communication_Score"].median()))
        soft = b.slider("Soft skills score", 0, 100, int(students["Soft_Skills_Score"].median()))
        dsa = c.number_input("DSA problems solved", 0, 10000, int(students["DSA_Problems_Solved"].median()))
        st.markdown("#### Projects and experience")
        a, b, c, d = st.columns(4)
        projects = a.number_input("Projects", 0, 100, int(students["Projects_Count"].median()))
        internships = b.number_input("Internships", 0, 50, int(students["Internships_Count"].median()))
        certifications = c.number_input("Certifications", 0, 100, int(students["Certifications_Count"].median()))
        hackathons = d.number_input("Hackathons", 0, 100, int(students["Hackathons_Participated"].median()))
        a, b, c, d = st.columns(4)
        opensource = a.number_input("Open-source contributions", 0, 10000, int(students["Open_Source_Contributions"].median()))
        github = b.number_input("GitHub contributions", 0, 20000, int(students["GitHub_Contributions"].median()))
        linkedin = c.slider("LinkedIn activity score", 0.0, 100.0, float(students["LinkedIn_Activity_Score"].median()), 1.0)
        extracurricular = d.number_input("Extracurricular activities", 0, 100, int(students["Extracurricular_Activities"].median()))
        a, b = st.columns(2)
        cp_rating = a.number_input("Competitive programming rating", 0, 5000, int(students["Competitive_Programming_Rating"].median()))
        study_hours = b.number_input("Study hours per week", 0, 100, int(students["Study_Hours_Per_Week"].median()))

    profile = {
        "Age": age, "Gender": gender, "State": state, "Branch": branch, "College_Tier": tier,
        "CGPA": cgpa, "Attendance_Percentage": attendance, "DSA_Problems_Solved": dsa,
        "Aptitude_Score": aptitude, "Communication_Score": communication,
        "Projects_Count": projects, "Internships_Count": internships,
        "Certifications_Count": certifications, "Open_Source_Contributions": opensource,
        "GitHub_Contributions": github, "LinkedIn_Activity_Score": linkedin,
        "Hackathons_Participated": hackathons, "Competitive_Programming_Rating": cp_rating,
        "Study_Hours_Per_Week": study_hours, "Soft_Skills_Score": soft,
        "Leadership_Experience": leadership, "Extracurricular_Activities": extracurricular
    }
    prob = placement_probability(model, profile)
    if prob >= 0.75:
        tone, color, headline = "Strong chances", "#2dd4bf", "This profile has a high estimated placement probability"
    elif prob >= 0.5:
        tone, color, headline = "Good chances", "#38bdf8", "This profile is more likely to be placed than not"
    elif prob >= 0.3:
        tone, color, headline = "Moderate chances", "#f59e0b", "There is room to strengthen this profile"
    else:
        tone, color, headline = "Needs improvement", "#f43f5e", "Focus on building skills and experience"

    left, right = st.columns([1, 1])
    with left:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number={"suffix": "%", "font": {"size": 46, "color": color}},
            gauge={"axis": {"range": [0, 100], "tickcolor": "#64748b"},
                   "bar": {"color": color, "thickness": 0.28}, "bgcolor": "rgba(0,0,0,0)",
                   "borderwidth": 0,
                   "steps": [{"range": [0, 30], "color": "rgba(244,63,94,.16)"},
                             {"range": [30, 60], "color": "rgba(245,158,11,.16)"},
                             {"range": [60, 100], "color": "rgba(45,212,191,.16)"}]}))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=0))
        st.plotly_chart(fig, **STRETCH)
    with right:
        st.markdown(f'<div class="verdict" style="background:{color}22;border-color:{color}66;"><h3 style="color:{color} !important;">{tone}</h3><p>{headline}. Estimated probability: <b>{prob * 100:.1f}%</b></p></div>', unsafe_allow_html=True)
        st.caption("This is a machine-learning estimate based on patterns in the supplied dataset, not a guarantee of employment.")

    t1, t2 = st.tabs(["What the model looks at", "Model evaluation"])
    with t1:
        fig = px.bar(importance, x=importance.values, y=importance.index, orientation="h",
                     labels={"x": "Importance", "y": ""}, title="Feature importance (Random Forest)")
        fig.update_traces(marker_color="#6366f1")
        plot(fig, height=520)
    with t2:
        cols4 = st.columns(4)
        for (key, value), col in zip(metrics.items(), cols4):
            col.metric(key, f"{value * 100:.1f}%")
        plot(px.imshow(cm, text_auto=True, x=classes, y=classes, color_continuous_scale="Purples",
                       labels=dict(x="Predicted", y="Actual", color="Count"),
                       title="Confusion matrix (25% test split)"), height=360)

# ================================================================ Employability
elif page == "Employability Analysis":
    hero("⭐ Employability Analysis", "Understand how practical skills, projects and experience relate to placement.")
    data = get_data()
    a, b = st.columns(2)
    with a:
        plot(px.box(data, x="Placement_Status", y="Aptitude_Score", color="Placement_Status",
                    color_discrete_map=STATUS_COLORS, title="Aptitude score by placement status"))
    with b:
        plot(px.box(data, x="Placement_Status", y="Communication_Score", color="Placement_Status",
                    color_discrete_map=STATUS_COLORS, title="Communication score by placement status"))
    c, d = st.columns(2)
    with c:
        internship_rate = rate_by(data, "Internships_Count")
        plot(px.line(internship_rate.sort_values("Internships_Count"), x="Internships_Count",
                     y="Placement rate (%)", markers=True, title="Placement rate by number of internships"))
    with d:
        plot(px.bar(rate_by(data, "Leadership_Experience"), x="Leadership_Experience",
                    y="Placement rate (%)", text_auto=".1f", title="Placement rate by leadership experience"))
    e, f = st.columns(2)
    with e:
        plot(px.scatter(data, x="Projects_Count", y="CGPA", color="Placement_Status",
                        color_discrete_map=STATUS_COLORS, title="Projects vs CGPA"))
    with f:
        plot(px.scatter(data, x="DSA_Problems_Solved", y="Package_LPA",
                        color="Placement_Status", color_discrete_map=STATUS_COLORS,
                        title="DSA practice vs package", labels={"Package_LPA": "Package (LPA)"}))

# ================================================================ Companies
elif page == "Company & Internship Records":
    hero("🏢 Company & Internship Records", "Log campus visits, roles, packages, interview questions and internship stipends.")
    if "flash" in st.session_state:
        st.toast(st.session_state.pop("flash"), icon="✅")
    t1, t2, t3 = st.tabs(["Records", "Add a record", "Insights"])
    with t1:
        search = st.text_input("Search company, role or question", placeholder="Try: Analyst, Developer, SQL")
        view = companies
        if search and len(companies):
            mask = companies.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
            view = companies[mask]
        if len(view):
            st.dataframe(view, hide_index=True, **STRETCH)
        else:
            st.info("No matching records.")
        st.download_button("⬇️ Download company records", companies.to_csv(index=False).encode("utf-8"),
                           "companies.csv", "text/csv")
    with t2:
        with st.form("company_add_form", clear_on_submit=True):
            a, b, c = st.columns(3)
            company = a.text_input("Company name*")
            visit_date = b.date_input("Visit date")
            role = c.text_input("Job role")
            d, e, f = st.columns(3)
            placed_count = d.number_input("Students placed", 0, 10000, 0)
            interns = e.number_input("Students taken for internship", 0, 10000, 0)
            stipend = f.number_input("Monthly stipend (₹)", 0, 1000000, 0, step=1000)
            g, h = st.columns(2)
            package = g.number_input("Package (LPA)", 0.0, 1000.0, 0.0, step=0.5)
            questions = h.text_area("Interview questions (separate with semicolons)")
            notes = st.text_area("Additional notes")
            add = st.form_submit_button("➕ Save company record", **STRETCH)
        if add:
            if not company.strip():
                st.error("Enter a company name.")
            else:
                newrow = {
                    "Company": company.strip(), "Visit_Date": str(visit_date), "Role": role.strip(),
                    "Students_Placed": int(placed_count), "Interns_Taken": int(interns),
                    "Stipend_INR": int(stipend), "Package_LPA": float(package),
                    "Questions": questions.strip(), "Notes": notes.strip()
                }
                companies = pd.concat([companies, pd.DataFrame([newrow])], ignore_index=True)
                save_companies(companies)
                st.session_state["flash"] = f"{company.strip()} saved"
                st.rerun()
    with t3:
        interns_num = pd.to_numeric(companies["Interns_Taken"], errors="coerce")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Companies", len(companies))
        c2.metric("Students placed", int(pd.to_numeric(companies["Students_Placed"], errors="coerce").fillna(0).sum()))
        c3.metric("Internship slots", int(interns_num.fillna(0).sum()))
        stip = pd.to_numeric(companies.loc[interns_num > 0, "Stipend_INR"], errors="coerce").mean() if len(companies) else np.nan
        c4.metric("Avg monthly stipend", f"₹{stip:,.0f}" if pd.notna(stip) else "N/A")
        if len(companies):
            a, b = st.columns(2)
            with a:
                plot(px.bar(companies, x="Company", y="Package_LPA", text_auto=True, title="Package offered (LPA)"))
            with b:
                plot(px.bar(companies, x="Company", y="Interns_Taken", text_auto=True, title="Internship seats by company"))
            plot(px.bar(companies, x="Company", y="Stipend_INR", text_auto=True, title="Monthly stipend by company (₹)"))
        else:
            st.info("Add a company record to see insights.")

# ================================================================ About

elif page == "About Project":
    hero(
        "ℹ️ About Placement Insights",
        "An engineering placement analytics and prediction system."
    )

    st.markdown("### Project Overview")
    st.write("""
    Placement Insights is a web-based application developed to analyse
    engineering student placement data. It helps explore placement trends,
    compare different engineering branches and understand the factors
    associated with student employability.

    The application also includes a machine learning model that estimates
    the placement probability of a student based on their academic
    performance, technical skills and other profile details.
    """)

    st.divider()

    st.markdown("### Problem Statement")
    st.write("""
    Understanding placement trends across engineering branches can be
    difficult when student information is stored in large datasets.

    This project provides an interactive platform to analyse student
    performance, placement outcomes and salary packages in one place.
    """)

    st.markdown("### Project Objectives")
    st.markdown("""
    - Analyse placement statistics across engineering branches.
    - Compare average salary packages and placement rates.
    - Study the relationship between academic performance and placements.
    - Evaluate technical skills, projects and internship experience.
    - Estimate placement probability using machine learning.
    - Maintain company visit and internship information.
    """)

    st.divider()

    st.markdown("### Methodology")
    st.markdown("""
    **1. Data Collection:** A structured engineering placement dataset
    containing academic, technical and placement-related information.

    **2. Data Preprocessing:** Handling missing values, preparing numerical
    and categorical features and organizing the dataset.

    **3. Data Analysis:** Using charts, graphs and statistical summaries
    to identify placement patterns.

    **4. Machine Learning:** Training a Random Forest classifier to
    estimate student placement probability.

    **5. Model Evaluation:** Evaluating model performance using accuracy,
    precision, recall, F1-score and a confusion matrix.
    """)

    st.divider()

    st.markdown("### Technologies Used")

    tech1, tech2, tech3 = st.columns(3)
    tech1.info("**Python**\n\nProgramming language")
    tech2.info("**Streamlit**\n\nWeb application framework")
    tech3.info("**Pandas & NumPy**\n\nData processing")

    tech4, tech5, tech6 = st.columns(3)
    tech4.info("**Plotly**\n\nInteractive visualizations")
    tech5.info("**Scikit-learn**\n\nMachine learning")
    tech6.info("**Random Forest**\n\nClassification algorithm")

    st.divider()

    st.markdown("### Future Scope")
    st.markdown("""
    - Integration with real college placement records.
    - Comparison of multiple machine learning algorithms.
    - More detailed company-wise placement analysis.
    - Improved prediction performance with additional data.
    - Integration of internship and job opportunity information.
    """)

    st.divider()

    st.markdown("### Dataset Information")
    st.write("""
    The application currently uses a synthetic engineering placement
    dataset containing 15,000 records and 25 columns.

    It includes branches such as CSE, IT, AIML, ECE, EEE, Mechanical,
    Civil and Chemical Engineering.

    The dataset is simulated and does not represent verified placement
    records from an actual college.
    """)

    a, b = st.columns(2)

    a.download_button(
        "⬇️ Download student CSV",
        students.to_csv(index=False).encode("utf-8"),
        "final_placement.csv",
        "text/csv",
        **STRETCH
    )

    b.download_button(
        "⬇️ Download companies CSV",
        companies.to_csv(index=False).encode("utf-8"),
        "companies.csv",
        "text/csv",
        **STRETCH
    )
