"""
Module 6: Interactive HR Analytics Dashboard (Streamlit)
------------------------------------------------------------
Run with:  streamlit run app.py
Reads the final processed dataset (../data/hr_rfm.csv) and renders an
interactive, filterable multi-tab dashboard covering every key feature:
performance, attendance, attrition, salary, segmentation, and RFM.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="HR Analytics Dashboard", layout="wide", page_icon="📊")

DATA_PATH = "hr_rfm.csv"


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["Joining_Date", "Exit_Date"])
    return df


df = load_data()

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
departments = st.sidebar.multiselect("Department", sorted(df["Department"].unique()),
                                      default=sorted(df["Department"].unique()))
genders = st.sidebar.multiselect("Gender", sorted(df["Gender"].unique()),
                                  default=sorted(df["Gender"].unique()))
attrition_filter = st.sidebar.multiselect("Attrition", sorted(df["Attrition"].unique()),
                                           default=sorted(df["Attrition"].unique()))

filtered = df[
    df["Department"].isin(departments) &
    df["Gender"].isin(genders) &
    df["Attrition"].isin(attrition_filter)
]

st.sidebar.markdown("---")
st.sidebar.metric("Filtered Employees", f"{len(filtered):,}")

# ---------------------------------------------------------------------------
# Header + KPIs
# ---------------------------------------------------------------------------
st.title("📊 HR Analytics Dashboard")
st.caption("Interactive workforce insights for data-driven HR decision making")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Employees", f"{len(filtered):,}")
k2.metric("Attrition Rate", f"{filtered['Attrition_Flag'].mean()*100:.1f}%")
k3.metric("Avg Salary", f"₹{filtered['Salary_Annual'].mean():,.0f}")
k4.metric("Avg Performance", f"{filtered['Performance_Rating'].mean():.2f} / 5")
k5.metric("Avg Attendance", f"{filtered['Attendance_Rate'].mean():.1f}%")

tabs = st.tabs([
    "Executive Overview", "Performance", "Attendance", "Salary",
    "Attrition", "Workforce", "Segmentation", "RFM Analysis", "Recommendations"
])

# --- Executive Overview ---
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(filtered["Department"].value_counts().reset_index(),
                      x="count", y="Department", orientation="h",
                      title="Headcount by Department")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.pie(filtered, names="Gender", title="Gender Split", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.histogram(filtered, x="Salary_Annual", nbins=40, title="Salary Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        att = filtered.groupby("Department")["Attrition_Flag"].mean().reset_index()
        att["Attrition_Flag"] *= 100
        fig = px.bar(att, x="Department", y="Attrition_Flag", title="Attrition Rate by Department (%)")
        st.plotly_chart(fig, use_container_width=True)

# --- Performance ---
with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(filtered, x="Performance_Rating", title="Performance Rating Distribution",
                            color="Performance_Segment")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        perf_dept = filtered.groupby("Department")["Performance_Rating"].mean().reset_index()
        fig = px.bar(perf_dept, x="Department", y="Performance_Rating", title="Avg Performance by Department")
        st.plotly_chart(fig, use_container_width=True)
    fig = px.box(filtered, x="Performance_Rating", y="Experience_Years", title="Experience vs Performance")
    st.plotly_chart(fig, use_container_width=True)

# --- Attendance ---
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        att_dept = filtered.groupby("Department")["Attendance_Rate"].mean().reset_index()
        fig = px.bar(att_dept, x="Department", y="Attendance_Rate", title="Avg Attendance by Department")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.pie(filtered, names="Attendance_Segment", title="Attendance Segment Split")
        st.plotly_chart(fig, use_container_width=True)
    fig = px.scatter(filtered, x="Attendance_Rate", y="Performance_Rating", color="Department",
                      title="Attendance vs Performance", opacity=0.6)
    st.plotly_chart(fig, use_container_width=True)

# --- Salary ---
with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(filtered, x="Department", y="Salary_Annual", title="Salary Spread by Department")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        sal_gender = filtered.groupby("Gender")["Salary_Annual"].mean().reset_index()
        fig = px.bar(sal_gender, x="Gender", y="Salary_Annual", title="Avg Salary by Gender")
        st.plotly_chart(fig, use_container_width=True)
    fig = px.scatter(filtered, x="Experience_Years", y="Salary_Annual", color="Department",
                      title="Experience vs Salary", opacity=0.6)
    st.plotly_chart(fig, use_container_width=True)

# --- Attrition ---
with tabs[4]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(filtered, names="Attrition", title="Overall Attrition")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        reasons = filtered[filtered["Attrition"] == "Yes"]["Attrition_Reason"].value_counts().reset_index()
        fig = px.bar(reasons, x="count", y="Attrition_Reason", orientation="h", title="Attrition Reasons")
        st.plotly_chart(fig, use_container_width=True)
    fig = px.bar(filtered.groupby("Attrition_Risk_Segment").size().reset_index(name="count"),
                 x="Attrition_Risk_Segment", y="count", title="Attrition Risk Segment Distribution")
    st.plotly_chart(fig, use_container_width=True)

# --- Workforce ---
with tabs[5]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(filtered, x="Age", nbins=25, title="Age Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(filtered, x="Tenure_Years", nbins=25, title="Tenure Distribution (Years)")
        st.plotly_chart(fig, use_container_width=True)
    fig = px.bar(filtered["City"].value_counts().reset_index(), x="City", y="count", title="Headcount by City")
    st.plotly_chart(fig, use_container_width=True)

# --- Segmentation ---
with tabs[6]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(filtered, names="KMeans_Segment", title="K-Means Cluster Segments")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(filtered.groupby("Promotion_Readiness").size().reset_index(name="count"),
                     x="Promotion_Readiness", y="count", title="Promotion Readiness")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Segment Cross-Tab: Performance vs Salary")
    cross = pd.crosstab(filtered["Performance_Segment"], filtered["Salary_Segment"])
    st.dataframe(cross, use_container_width=True)

# --- RFM Analysis ---
with tabs[7]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(filtered["RFM_Segment"].value_counts().reset_index(),
                      x="count", y="RFM_Segment", orientation="h", title="RFM Segment Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter_3d(filtered, x="R_Score", y="F_Score", z="M_Score", color="RFM_Segment",
                             title="RFM 3D Scatter", opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        filtered[["Employee_ID", "First_Name", "Last_Name", "Department",
                  "R_Score", "F_Score", "M_Score", "RFM_Segment"]].head(50),
        use_container_width=True
    )

# --- Recommendations ---
with tabs[8]:
    st.subheader("Automated Business Recommendations")
    try:
        with open("../reports/business_recommendations.md") as f:
            st.markdown(f.read())
    except FileNotFoundError:
        st.warning("Run 06_business_recommendations.py first to generate this report.")

st.sidebar.markdown("---")
st.sidebar.caption("HR Analytics Dashboard · Built with Streamlit & Plotly")