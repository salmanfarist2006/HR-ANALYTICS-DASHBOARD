"""
Module 0: HR Dataset Generation
--------------------------------
Generates a realistic synthetic HR dataset for the Analytics Dashboard project.

Why synthetic + intentionally "messy":
Real HR data is never clean. To make the later Data Cleaning module meaningful
(and demonstrably useful in an interview), this script deliberately injects
duplicates, missing values, inconsistent text casing, and a few outliers.

Output: hr_raw.csv
"""

import numpy as np
import pandas as pd
from faker import Faker
import random
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
N_EMPLOYEES = 2500          # portfolio-scale: enough to be realistic, fast to process
random.seed(SEED)
np.random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

OUTPUT_PATH = "hr_raw.csv"

DEPARTMENTS = {
    "Sales": ["Sales Executive", "Sales Manager", "Account Manager", "Regional Sales Head"],
    "Engineering": ["Software Engineer", "Senior Engineer", "Engineering Manager", "QA Engineer"],
    "HR": ["HR Executive", "HR Manager", "Talent Acquisition Specialist", "HR Business Partner"],
    "Finance": ["Financial Analyst", "Accountant", "Finance Manager", "Auditor"],
    "Marketing": ["Marketing Executive", "Content Strategist", "Marketing Manager", "SEO Specialist"],
    "Operations": ["Operations Executive", "Operations Manager", "Logistics Coordinator", "Process Analyst"],
    "IT Support": ["IT Support Engineer", "System Administrator", "IT Manager", "Network Engineer"],
    "Customer Support": ["Support Executive", "Support Team Lead", "Customer Success Manager"],
}

CITIES = ["Chennai", "Bangalore", "Mumbai", "Delhi", "Hyderabad", "Pune", "Kolkata", "Ahmedabad"]
EDUCATION = ["Bachelor's", "Master's", "PhD", "Diploma"]
EMPLOYMENT_TYPE = ["Full-Time", "Part-Time", "Contract"]
ATTRITION_REASONS = [
    "Better Opportunity", "Compensation", "Relocation", "Work-Life Balance",
    "Career Growth", "Management Issues", "Health Reasons", "Retirement"
]

# Salary bands per department (min, max) in INR (annual, in thousands for readability then scaled)
SALARY_BANDS = {
    "Sales": (350000, 1400000),
    "Engineering": (500000, 2500000),
    "HR": (350000, 1300000),
    "Finance": (400000, 1600000),
    "Marketing": (350000, 1400000),
    "Operations": (300000, 1200000),
    "IT Support": (350000, 1500000),
    "Customer Support": (280000, 900000),
}


def random_date(start_year=2015, end_year=2024):
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))


def generate_employee(emp_id: int) -> dict:
    """Generate a single realistic employee record."""
    dept = random.choice(list(DEPARTMENTS.keys()))
    role = random.choice(DEPARTMENTS[dept])
    gender = random.choice(["Male", "Female"])
    first = fake.first_name_male() if gender == "Male" else fake.first_name_female()
    last = fake.last_name()

    join_date = random_date(2015, 2023)
    age = random.randint(22, 58)

    min_sal, max_sal = SALARY_BANDS[dept]
    # Seniority-ish bump: older employees skew toward higher salary within band
    seniority_factor = min(1.0, (age - 22) / 36)
    salary = int(np.random.normal(
        loc=min_sal + (max_sal - min_sal) * (0.3 + 0.5 * seniority_factor),
        scale=(max_sal - min_sal) * 0.12
    ))
    salary = max(min_sal, min(max_sal, salary))

    performance_rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.15, 0.40, 0.28, 0.12])
    attendance_rate = round(np.clip(np.random.normal(92, 6), 55, 100), 1)
    training_hours = max(0, int(np.random.normal(24, 12)))
    wfh_days_per_month = random.randint(0, 12)
    overtime_hours_month = max(0, int(np.random.normal(6, 6)))
    leaves_taken = random.randint(0, 30)
    job_satisfaction = np.random.choice([1, 2, 3, 4, 5], p=[0.06, 0.14, 0.30, 0.32, 0.18])

    experience_years = round(random.uniform(0.5, min(30, age - 21)), 1)

    days_since_join = (datetime(2024, 12, 31) - join_date).days
    promoted = random.random() < 0.35 and days_since_join > 365
    last_promotion_days_ago = random.randint(30, min(days_since_join, 2000)) if promoted else None

    attrition = random.random() < 0.16
    exit_date = None
    attrition_reason = None
    if attrition:
        exit_date = join_date + timedelta(days=random.randint(180, max(200, days_since_join)))
        if exit_date > datetime(2024, 12, 31):
            exit_date = datetime(2024, 12, 31)
        attrition_reason = random.choice(ATTRITION_REASONS)

    manager_name = f"{fake.first_name()} {fake.last_name()}"

    record = {
        "Employee_ID": f"EMP{emp_id:05d}",
        "First_Name": first,
        "Last_Name": last,
        "Gender": gender,
        "Age": age,
        "Department": dept,
        "Job_Role": role,
        "City": random.choice(CITIES),
        "Education": random.choice(EDUCATION),
        "Employment_Type": random.choice(EMPLOYMENT_TYPE),
        "Manager_Name": manager_name,
        "Joining_Date": join_date.strftime("%Y-%m-%d"),
        "Experience_Years": experience_years,
        "Salary_Annual": salary,
        "Performance_Rating": performance_rating,
        "Attendance_Rate": attendance_rate,
        "Training_Hours": training_hours,
        "WFH_Days_Per_Month": wfh_days_per_month,
        "Overtime_Hours_Month": overtime_hours_month,
        "Leaves_Taken": leaves_taken,
        "Job_Satisfaction": job_satisfaction,
        "Last_Promotion_Days_Ago": last_promotion_days_ago,
        "Attrition": "Yes" if attrition else "No",
        "Exit_Date": exit_date.strftime("%Y-%m-%d") if exit_date else None,
        "Attrition_Reason": attrition_reason,
    }
    return record


def inject_messiness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Intentionally dirty the dataset so the Data Cleaning module has real work
    to do. This mirrors common real-world HR data issues.
    """
    df = df.copy()
    n = len(df)
    rng = np.random.default_rng(SEED)

    # 1) Duplicate ~1.5% of rows
    dup_idx = rng.choice(df.index, size=int(n * 0.015), replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    # 2) Missing values scattered across a few columns
    for col, frac in [("Attendance_Rate", 0.02), ("Training_Hours", 0.015),
                       ("Job_Satisfaction", 0.02), ("City", 0.01), ("Manager_Name", 0.01)]:
        idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[idx, col] = np.nan

    # 3) Inconsistent text casing / spacing in Department and City
    idx = rng.choice(df.index, size=int(len(df) * 0.05), replace=False)
    df.loc[idx, "Department"] = df.loc[idx, "Department"].str.upper()
    idx2 = rng.choice(df.index, size=int(len(df) * 0.03), replace=False)
    df.loc[idx2, "City"] = df.loc[idx2, "City"].apply(lambda x: f" {x.lower()} " if pd.notna(x) else x)

    # 4) A few salary outliers (data entry errors)
    idx = rng.choice(df.index, size=8, replace=False)
    df.loc[idx, "Salary_Annual"] = (df.loc[idx, "Salary_Annual"] * rng.choice([10, 0.05], size=8)).astype(int)

    # 5) Negative / impossible attendance values (entry error)
    idx = rng.choice(df.index, size=5, replace=False)
    df.loc[idx, "Attendance_Rate"] = -5

    # 6) Inconsistent date format for a handful of joining dates
    idx = rng.choice(df.index, size=10, replace=False)
    df.loc[idx, "Joining_Date"] = pd.to_datetime(df.loc[idx, "Joining_Date"]).dt.strftime("%d/%m/%Y")

    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle


def main():
    print(f"Generating {N_EMPLOYEES} synthetic employee records...")
    records = [generate_employee(i + 1) for i in range(N_EMPLOYEES)]
    df = pd.DataFrame(records)

    df = inject_messiness(df)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved raw dataset -> {OUTPUT_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Attrition rate (raw, before cleaning): {(df['Attrition']=='Yes').mean():.2%}")


if __name__ == "__main__":
    main()