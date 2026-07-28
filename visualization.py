"""
Module 4: Exploratory Data Analysis / Visualization
------------------------------------------------------
Generates the core chart set for the HR Analytics project as static PNGs
(for README/report embedding) using matplotlib/seaborn.

Input:  hr_rfm.csv
Output: images/*.png
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

INPUT_PATH = "hr_rfm.csv"
IMG_DIR = "images"

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 110


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Joining_Date", "Exit_Date"])


def save(fig, name):
    os.makedirs(IMG_DIR, exist_ok=True)
    path = os.path.join(IMG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart -> {path}")


def chart_department_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df["Department"].value_counts().index
    sns.countplot(data=df, y="Department", order=order, ax=ax)
    ax.set_title("Employee Distribution by Department")
    ax.set_xlabel("Number of Employees")
    save(fig, "01_department_distribution.png")


def chart_gender_distribution(df):
    fig, ax = plt.subplots(figsize=(5, 5))
    df["Gender"].value_counts().plot.pie(autopct="%1.1f%%", ax=ax, ylabel="")
    ax.set_title("Gender Distribution")
    save(fig, "02_gender_distribution.png")


def chart_salary_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["Salary_Annual"], bins=40, kde=True, ax=ax)
    ax.set_title("Salary Distribution (Annual, INR)")
    ax.set_xlabel("Annual Salary")
    save(fig, "03_salary_distribution.png")


def chart_age_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["Age"], bins=25, kde=True, ax=ax, color="teal")
    ax.set_title("Age Distribution")
    save(fig, "04_age_distribution.png")


def chart_performance_ratings(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="Performance_Rating", ax=ax, palette="crest")
    ax.set_title("Performance Rating Distribution")
    save(fig, "05_performance_ratings.png")


def chart_attendance_trend(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    dept_att = df.groupby("Department")["Attendance_Rate"].mean().sort_values()
    dept_att.plot.barh(ax=ax, color="seagreen")
    ax.set_title("Average Attendance Rate by Department")
    ax.set_xlabel("Attendance Rate (%)")
    save(fig, "06_attendance_by_department.png")


def chart_attrition(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    df["Attrition"].value_counts().plot.pie(autopct="%1.1f%%", ax=axes[0], ylabel="")
    axes[0].set_title("Overall Attrition Rate")

    attrition_by_dept = df.groupby("Department")["Attrition_Flag"].mean().sort_values(ascending=False) * 100
    attrition_by_dept.plot.bar(ax=axes[1], color="indianred")
    axes[1].set_title("Attrition Rate by Department (%)")
    axes[1].tick_params(axis="x", rotation=45)
    save(fig, "07_attrition_overview.png")


def chart_experience_vs_performance(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x="Performance_Rating", y="Experience_Years", ax=ax, palette="mako")
    ax.set_title("Experience Years vs Performance Rating")
    save(fig, "08_experience_vs_performance.png")


def chart_promotion_rate(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    promo_rate = (df["Promotion_Readiness"] == "Promotion Ready").groupby(df["Department"]).mean().sort_values() * 100
    promo_rate.plot.barh(ax=ax, color="darkorange")
    ax.set_title("Promotion-Ready Employees by Department (%)")
    save(fig, "09_promotion_readiness_by_department.png")


def chart_training_hours(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["Training_Hours"], bins=30, kde=True, ax=ax, color="purple")
    ax.set_title("Training Hours Distribution")
    save(fig, "10_training_hours_distribution.png")


def chart_rfm_segments(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df["RFM_Segment"].value_counts().index
    sns.countplot(data=df, y="RFM_Segment", order=order, ax=ax, palette="flare")
    ax.set_title("Employee Distribution by RFM Segment")
    save(fig, "11_rfm_segment_distribution.png")


def main():
    df = load_data(INPUT_PATH)
    chart_department_distribution(df)
    chart_gender_distribution(df)
    chart_salary_distribution(df)
    chart_age_distribution(df)
    chart_performance_ratings(df)
    chart_attendance_trend(df)
    chart_attrition(df)
    chart_experience_vs_performance(df)
    chart_promotion_rate(df)
    chart_training_hours(df)
    chart_rfm_segments(df)
    print("\nAll EDA charts generated successfully.")


if __name__ == "__main__":
    main()