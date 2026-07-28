import pandas as pd
import numpy as np
 
INPUT_PATH = "hr_raw.csv"
OUTPUT_PATH = "hr_cleaned.csv"
 
 
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df
 
 
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows and duplicate Employee_IDs (keep first)."""
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="Employee_ID", keep="first")
    after = len(df)
    print(f"Removed duplicates: {before - after} rows dropped")
    return df.reset_index(drop=True)
 
 
def standardize_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix inconsistent casing/whitespace in categorical text columns.
    E.g. 'ENGINEERING', 'engineering', ' Engineering ' -> 'Engineering'
    """
    text_cols = ["Department", "Job_Role", "City", "Education", "Employment_Type",
                 "Gender", "Manager_Name", "First_Name", "Last_Name", "Attrition_Reason"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
            df[col] = df[col].replace({"Nan": np.nan, "None": np.nan})
    print("Standardized text casing/whitespace across categorical columns")
    return df
 
 
def fix_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Joining_Date and Exit_Date to a consistent datetime format,
    handling mixed formats (YYYY-MM-DD and DD/MM/YYYY)."""
    for col in ["Joining_Date", "Exit_Date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=False, format="mixed")
    print("Standardized date formats for Joining_Date and Exit_Date")
    return df
 
 
def validate_salary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag and correct salary data-entry errors.
    Approach: compute department-level valid range from the 1st-99th percentile,
    then cap (winsorize) values that fall wildly outside — rather than dropping
    the employee, since salary is often recoverable via manager confirmation
    in a real workflow. Here we cap at the department's 1st/99th percentile.
    """
    df["Salary_Annual"] = pd.to_numeric(df["Salary_Annual"], errors="coerce")
 
    def cap_group(group):
        lower = group.quantile(0.01)
        upper = group.quantile(0.99)
        return group.clip(lower=lower, upper=upper)
 
    before_outliers = df["Salary_Annual"].copy()
    df["Salary_Annual"] = df.groupby("Department")["Salary_Annual"].transform(cap_group)
    n_capped = (before_outliers != df["Salary_Annual"]).sum()
    print(f"Validated salary ranges: capped {n_capped} extreme outliers per-department (1st/99th percentile)")
    return df
 
 
def fix_attendance(df: pd.DataFrame) -> pd.DataFrame:
    """Attendance rate must be between 0-100. Negative/impossible values are
    treated as data entry errors and replaced with the department median."""
    df["Attendance_Rate"] = pd.to_numeric(df["Attendance_Rate"], errors="coerce")
    invalid_mask = (df["Attendance_Rate"] < 0) | (df["Attendance_Rate"] > 100)
    n_invalid = invalid_mask.sum()
    df.loc[invalid_mask, "Attendance_Rate"] = np.nan
 
    df["Attendance_Rate"] = df["Attendance_Rate"].fillna(
        df.groupby("Department")["Attendance_Rate"].transform("median")
    )
    print(f"Fixed {n_invalid} invalid attendance values (out of 0-100 range)")
    return df
 
 
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Missing-value strategy, column by column:
    - Attendance_Rate: already handled (department median)
    - Training_Hours: fill with department median (numeric, skewed)
    - Job_Satisfaction: fill with overall mode (ordinal scale, discrete)
    - City: fill with 'Unknown' (categorical, no reliable inference)
    - Manager_Name: fill with 'Unassigned' (categorical, no reliable inference)
    - Exit_Date / Attrition_Reason: legitimately null for active employees, left as-is
    """
    df["Training_Hours"] = pd.to_numeric(df["Training_Hours"], errors="coerce")
    df["Training_Hours"] = df["Training_Hours"].fillna(
        df.groupby("Department")["Training_Hours"].transform("median")
    )
 
    df["Job_Satisfaction"] = df["Job_Satisfaction"].fillna(df["Job_Satisfaction"].mode()[0])
    df["City"] = df["City"].fillna("Unknown")
    df["Manager_Name"] = df["Manager_Name"].fillna("Unassigned")
 
    remaining_na = df.isna().sum()
    print("Missing values handled. Remaining nulls per column (legitimate, e.g. active employees):")
    print(remaining_na[remaining_na > 0].to_string())
    return df
 
 
def calculate_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add analysis-ready derived columns used throughout later modules."""
    reference_date = pd.Timestamp("2024-12-31")
 
    df["Tenure_Years"] = ((reference_date - df["Joining_Date"]).dt.days / 365.25).round(2)
    df["Age_At_Joining"] = (df["Age"] - df["Tenure_Years"]).round().astype("Int64")
    df["Attrition_Flag"] = (df["Attrition"] == "Yes").astype(int)
    df["Salary_Per_Experience_Year"] = (
        df["Salary_Annual"] / df["Experience_Years"].replace(0, 0.5)
    ).round(2)
 
    # Days since last promotion: if never promoted, use tenure in days as proxy
    df["Days_Since_Last_Promotion"] = df["Last_Promotion_Days_Ago"].fillna(
        (reference_date - df["Joining_Date"]).dt.days
    )
 
    print("Added derived columns: Tenure_Years, Age_At_Joining, Attrition_Flag, "
          "Salary_Per_Experience_Year, Days_Since_Last_Promotion")
    return df
 
 
def detect_outliers_report(df: pd.DataFrame) -> None:
    """Print an IQR-based outlier report for key numeric columns (diagnostic only,
    does not modify data further — salary already handled explicitly above)."""
    numeric_cols = ["Age", "Salary_Annual", "Experience_Years", "Training_Hours"]
    print("\nOutlier scan (IQR method):")
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"  {col}: {n_out} potential outliers (bounds: {lower:.1f} - {upper:.1f})")
 
 
def main():
    df = load_data(INPUT_PATH)
    df = remove_duplicates(df)
    df = standardize_text(df)
    df = fix_dates(df)
    df = validate_salary(df)
    df = fix_attendance(df)
    df = handle_missing_values(df)
    df = calculate_derived_columns(df)
    detect_outliers_report(df)
 
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nCleaned dataset saved -> {OUTPUT_PATH}")
    print(f"Final shape: {df.shape}")
 
 
if __name__ == "__main__":
    main()
 