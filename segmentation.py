"""
Module 2: Employee Segmentation
---------------------------------
Segments employees using explainable, rule-based business logic (primary,
what HR will actually trust and act on), plus an optional K-Means cluster
segmentation as a data-science cross-check.

Input:  hr_cleaned.csv
Output: hr_segmented.csv
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

INPUT_PATH = "hr_cleaned.csv"
OUTPUT_PATH = "hr_segmented.csv"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Joining_Date", "Exit_Date"])
    return df


# ---------------------------------------------------------------------------
# Rule-based segments
# ---------------------------------------------------------------------------

def segment_performance(df: pd.DataFrame) -> pd.Series:
    """Performance tier from rating (1-5 scale)."""
    return pd.cut(
        df["Performance_Rating"],
        bins=[0, 2, 3, 5],
        labels=["Low Performer", "Medium Performer", "High Performer"],
    )


def segment_salary(df: pd.DataFrame) -> pd.Series:
    """Salary tier computed WITHIN each department, since fair comparison
    only makes sense relative to peers doing similar work."""
    def tier(group):
        return pd.qcut(group, q=3, labels=["Low Salary", "Medium Salary", "High Salary"], duplicates="drop")
    return df.groupby("Department")["Salary_Annual"].transform(tier)


def segment_attendance(df: pd.DataFrame) -> pd.Series:
    conditions = [
        df["Attendance_Rate"] >= 95,
        df["Attendance_Rate"] >= 85,
    ]
    choices = ["High Attendance", "Moderate Attendance"]
    return np.select(conditions, choices, default="Poor Attendance")


def segment_attrition_risk(df: pd.DataFrame) -> pd.Series:
    """
    Heuristic attrition-risk score combining job satisfaction, attendance,
    overtime, and time since last promotion. Higher score = higher risk.
    This is a business-rule scorecard (transparent, explainable to HR),
    not a black-box model — intentional for an HR-facing deliverable.
    """
    score = (
        (df["Job_Satisfaction"] <= 2).astype(int) * 2 +
        (df["Attendance_Rate"] < 85).astype(int) * 1 +
        (df["Overtime_Hours_Month"] > 15).astype(int) * 1 +
        (df["Days_Since_Last_Promotion"] > 1000).astype(int) * 1 +
        (df["Performance_Rating"] <= 2).astype(int) * 1
    )
    return np.where(score >= 3, "High Attrition Risk", "Low Attrition Risk")


def segment_promotion_ready(df: pd.DataFrame) -> pd.Series:
    """Promotion-ready: strong performer, tenured, decent attendance, not
    promoted recently."""
    ready = (
        (df["Performance_Rating"] >= 4) &
        (df["Tenure_Years"] >= 1.5) &
        (df["Attendance_Rate"] >= 85) &
        (df["Days_Since_Last_Promotion"] > 365)
    )
    return np.where(ready, "Promotion Ready", "Not Ready")


def apply_rule_based_segments(df: pd.DataFrame) -> pd.DataFrame:
    df["Performance_Segment"] = segment_performance(df)
    df["Salary_Segment"] = segment_salary(df)
    df["Attendance_Segment"] = segment_attendance(df)
    df["Attrition_Risk_Segment"] = segment_attrition_risk(df)
    df["Promotion_Readiness"] = segment_promotion_ready(df)
    print("Applied rule-based segments: Performance, Salary, Attendance, "
          "Attrition Risk, Promotion Readiness")
    return df


# ---------------------------------------------------------------------------
# K-Means cluster segmentation (data-science cross-check)
# ---------------------------------------------------------------------------

def apply_kmeans_segments(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    Clusters employees on performance, salary, attendance, tenure and
    satisfaction to see whether unsupervised grouping agrees with the
    rule-based segments above. Cluster numbers are relabeled by mean
    performance so they read consistently (0 = needs attention ... 3 = star).
    """
    features = ["Performance_Rating", "Salary_Annual", "Attendance_Rate",
                "Tenure_Years", "Job_Satisfaction"]
    X = df[features].copy()
    X_scaled = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    raw_labels = km.fit_predict(X_scaled)

    # Order clusters by mean performance rating so labels are interpretable
    cluster_perf = pd.Series(raw_labels).groupby(raw_labels).apply(
        lambda idx: df.loc[idx.index, "Performance_Rating"].mean()
    )
    order = cluster_perf.sort_values().index.tolist()
    label_map = {old: new for new, old in enumerate(order)}
    ranked_labels = [label_map[l] for l in raw_labels]

    tier_names = {0: "Needs Development (Cluster)", 1: "Developing (Cluster)",
                  2: "Solid Contributor (Cluster)", 3: "Star Employee (Cluster)"}
    df["KMeans_Cluster"] = ranked_labels
    df["KMeans_Segment"] = [tier_names.get(l, f"Cluster {l}") for l in ranked_labels]
    print(f"Applied K-Means clustering (k={n_clusters}) as a cross-check against rule-based segments")
    return df


def main():
    df = load_data(INPUT_PATH)
    df = apply_rule_based_segments(df)
    df = apply_kmeans_segments(df)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSegmented dataset saved -> {OUTPUT_PATH}")

    print("\nSegment distribution summary:")
    for col in ["Performance_Segment", "Salary_Segment", "Attendance_Segment",
                "Attrition_Risk_Segment", "Promotion_Readiness", "KMeans_Segment"]:
        print(f"\n{col}:")
        print(df[col].value_counts().to_string())


if __name__ == "__main__":
    main()