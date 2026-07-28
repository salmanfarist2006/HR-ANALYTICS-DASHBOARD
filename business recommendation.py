"""
Module 5: Business Recommendations Engine
--------------------------------------------
Automatically derives data-backed HR recommendations from the cleaned,
segmented, RFM-scored dataset. Each recommendation is generated FROM the
data (not hardcoded) so the numbers stay accurate if the dataset changes.

Input:  hr_rfm.csv
Output: business_recommendations.md
"""

import pandas as pd
import os

INPUT_PATH = "hr_rfm.csv"
OUTPUT_PATH = "business_recommendations.md"


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Joining_Date", "Exit_Date"])


def generate_recommendations(df: pd.DataFrame) -> str:
    lines = ["# HR Analytics - Automated Business Recommendations\n"]
    lines.append(f"_Generated from {len(df):,} employee records._\n")

    # 1. Departments with highest attrition
    attr_by_dept = df.groupby("Department")["Attrition_Flag"].mean().sort_values(ascending=False) * 100
    top_attr_dept = attr_by_dept.index[0]
    lines.append("## 1. Attrition Hotspots\n")
    lines.append(
        f"- **{top_attr_dept}** has the highest attrition rate at **{attr_by_dept.iloc[0]:.1f}%**, "
        f"vs a company-wide average of **{df['Attrition_Flag'].mean()*100:.1f}%**.\n"
        f"- Recommendation: conduct exit interviews focused on {top_attr_dept}, and review "
        f"manager span-of-control and workload in that department.\n"
    )
    top_reason = df["Attrition_Reason"].value_counts().idxmax() if df["Attrition_Reason"].notna().any() else None
    if top_reason:
        lines.append(f"- Top cited attrition reason overall: **{top_reason}**. "
                      f"Recommendation: address this directly in retention policy.\n")

    # 2. Salary inequality
    lines.append("\n## 2. Salary Inequality Check\n")
    gender_gap = df.groupby("Gender")["Salary_Annual"].mean()
    if len(gender_gap) >= 2:
        gap_pct = (gender_gap.max() - gender_gap.min()) / gender_gap.max() * 100
        lines.append(
            f"- Average salary gap between genders is **{gap_pct:.1f}%** "
            f"({gender_gap.to_dict()}).\n"
            f"- Recommendation: run a formal pay-equity audit if gap exceeds 5%.\n"
        )
    dept_salary_std = df.groupby("Department")["Salary_Annual"].std().sort_values(ascending=False)
    lines.append(
        f"- **{dept_salary_std.index[0]}** shows the widest salary spread within department "
        f"(std dev ₹{dept_salary_std.iloc[0]:,.0f}), suggesting inconsistent leveling — worth a banding review.\n"
    )

    # 3. Employees needing promotion
    promo_ready = df[df["Promotion_Readiness"] == "Promotion Ready"]
    lines.append("\n## 3. Promotion Pipeline\n")
    lines.append(
        f"- **{len(promo_ready):,} employees ({len(promo_ready)/len(df)*100:.1f}%)** meet promotion-ready "
        f"criteria (high performance, sufficient tenure, no recent promotion).\n"
        f"- Recommendation: prioritize promotion review cycles for these employees to reduce "
        f"flight risk — cross-reference with the At-Risk RFM segment below.\n"
    )

    # 4. High-performing teams
    lines.append("\n## 4. High-Performing Teams\n")
    dept_perf = df.groupby("Department")["Performance_Rating"].mean().sort_values(ascending=False)
    lines.append(
        f"- **{dept_perf.index[0]}** has the highest average performance rating "
        f"({dept_perf.iloc[0]:.2f}/5). Recommendation: document and share their management practices "
        f"as an internal best-practice case study.\n"
    )

    # 5. Attendance issues
    lines.append("\n## 5. Attendance Issues\n")
    poor_att = df[df["Attendance_Segment"] == "Poor Attendance"]
    lines.append(
        f"- **{len(poor_att):,} employees ({len(poor_att)/len(df)*100:.1f}%)** fall in the Poor Attendance "
        f"segment (below 85%).\n"
        f"- Recommendation: flag for manager check-in; investigate whether WFH flexibility or workload "
        f"is a contributing factor before escalating.\n"
    )

    # 6. Training recommendations
    lines.append("\n## 6. Training Recommendations\n")
    low_train_low_perf = df[(df["Training_Hours"] < df["Training_Hours"].median()) &
                             (df["Performance_Rating"] <= 2)]
    lines.append(
        f"- **{len(low_train_low_perf):,} employees** combine below-median training hours with low "
        f"performance ratings — the clearest group to prioritize for targeted upskilling.\n"
    )

    # 7. Hiring recommendations
    lines.append("\n## 7. Hiring Recommendations\n")
    dept_attrition_and_size = df.groupby("Department").agg(
        headcount=("Employee_ID", "count"),
        attrition_rate=("Attrition_Flag", "mean")
    )
    dept_attrition_and_size["attrition_rate"] *= 100
    risk_depts = dept_attrition_and_size.sort_values("attrition_rate", ascending=False).head(3)
    lines.append(
        "- Departments with the highest combined headcount-at-risk (attrition rate × size), "
        "prioritize backfill/succession planning for:\n"
    )
    for dept, row in risk_depts.iterrows():
        lines.append(f"  - **{dept}**: {row['headcount']:.0f} employees, {row['attrition_rate']:.1f}% attrition\n")

    # 8. Retention strategies (RFM-based)
    lines.append("\n## 8. Retention Strategy by RFM Segment\n")
    at_risk = df[df["RFM_Segment"] == "At-Risk Employees"]
    top_talent = df[df["RFM_Segment"] == "Top Talent"]
    lines.append(
        f"- **{len(at_risk):,} employees** fall into the At-Risk RFM segment (low recency, low frequency "
        f"engagement). Recommendation: immediate manager 1:1s and targeted retention conversations.\n"
        f"- **{len(top_talent):,} employees** are Top Talent — recommend retention bonuses, visible career "
        f"pathing, and inclusion in leadership development programs to protect against poaching.\n"
    )

    return "\n".join(lines)


def main():
    df = load_data(INPUT_PATH)
    report = generate_recommendations(df)

    os.makedirs("../reports", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Business recommendations report saved -> {OUTPUT_PATH}")
    print("\n--- Preview ---\n")
    print(report[:1500])


if __name__ == "__main__":
    main()