"""
Module 3: HR RFM Analysis
---------------------------
Adapts the classic marketing RFM model (Recency, Frequency, Monetary) to
an HR context:

    Recency   -> Days since last promotion/training (lower = better, i.e.
                 more "recently engaged" by the org)
    Frequency -> Attendance rate (proxy for consistent engagement)
    Monetary  -> Salary (proxy for organizational investment/contribution)

Each dimension is scored 1-5 by quintile, combined into an RFM segment.

Input:  hr_segmented.csv
Output: hr_rfm.csv
"""

import pandas as pd
import numpy as np

INPUT_PATH = "hr_segmented.csv"
OUTPUT_PATH = "hr_rfm.csv"


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Joining_Date", "Exit_Date"])


def score_quintile(series: pd.Series, reverse: bool = False) -> pd.Series:
    """
    Score a numeric series 1-5 by quintile.
    reverse=True means a LOWER raw value gets a HIGHER score (used for
    Recency, where fewer days since last promotion/training = better).
    """
    try:
        scores = pd.qcut(series.rank(method="first"), q=5, labels=[1, 2, 3, 4, 5])
    except ValueError:
        # Fallback if too few unique values for 5 bins
        scores = pd.qcut(series.rank(method="first"), q=min(5, series.nunique()),
                          labels=False) + 1
    scores = scores.astype(int)
    if reverse:
        scores = 6 - scores
    return scores


def calculate_rfm(df: pd.DataFrame) -> pd.DataFrame:
    # Recency: Days_Since_Last_Promotion already computed in cleaning step
    # (uses tenure as proxy when never promoted). Lower days = more recent = better.
    df["R_Score"] = score_quintile(df["Days_Since_Last_Promotion"], reverse=True)

    # Frequency: attendance rate as engagement proxy. Higher = better.
    df["F_Score"] = score_quintile(df["Attendance_Rate"], reverse=False)

    # Monetary: salary as investment/contribution proxy. Higher = better.
    df["M_Score"] = score_quintile(df["Salary_Annual"], reverse=False)

    df["RFM_Score"] = df["R_Score"].astype(str) + df["F_Score"].astype(str) + df["M_Score"].astype(str)
    df["RFM_Total"] = df["R_Score"] + df["F_Score"] + df["M_Score"]

    print("Calculated R, F, M quintile scores (1-5 each)")
    return df


def assign_rfm_segment(row) -> str:
    """
    Map RFM score combinations to HR-meaningful categories.
    Logic mirrors classic customer RFM segmentation, relabeled for HR:
    """
    r, f, m = row["R_Score"], row["F_Score"], row["M_Score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Top Talent"
    elif f >= 4 and m >= 3 and r < 4:
        return "Loyal Employees"
    elif r >= 4 and (f >= 3 or m >= 3) and not (f >= 4 and m >= 4):
        return "Potential Stars"
    elif r <= 2 and f <= 2:
        return "At-Risk Employees"
    elif m <= 2 and f <= 2:
        return "Needs Development"
    else:
        return "Steady Contributors"


def main():
    df = load_data(INPUT_PATH)
    df = calculate_rfm(df)
    df["RFM_Segment"] = df.apply(assign_rfm_segment, axis=1)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nRFM dataset saved -> {OUTPUT_PATH}")

    print("\nRFM Segment distribution:")
    print(df["RFM_Segment"].value_counts().to_string())

    print("\nAverage RFM_Total by segment (sanity check):")
    print(df.groupby("RFM_Segment")["RFM_Total"].mean().sort_values(ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()