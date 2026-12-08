import numpy as np
import pandas as pd


def _rng(seed: int | None = None):
    return np.random.default_rng(seed)


def finance(n: int, seed: int | None = None) -> pd.DataFrame:
    r = _rng(seed)
    age = r.integers(21, 75, n)
    income = r.normal(85000, 42000, n).clip(18000, 350000)
    debt = r.uniform(0.03, 0.72, n)
    score = (850 - debt * 340 - r.normal(25, 65, n)).clip(300, 850).round().astype(int)
    loan = r.normal(income * r.uniform(0.08, 0.55, n), income * 0.08).clip(1000, 250000)
    status = np.select([score < 580, score < 670], ["Rejected", "Review"], default="Approved")
    return pd.DataFrame({"Customer_ID": np.arange(10001, 10001+n), "Age": age, "Annual_Income": income.round(2), "Credit_Score": score, "Debt_to_Income_Ratio": debt.round(4), "Loan_Amount": loan.round(2), "Loan_Status": status, "Fraud_Score": r.beta(2, 12, n).round(4), "Risk_Category": np.where(score < 580, "High", np.where(score < 670, "Medium", "Low"))})


def insurance(n: int, seed: int | None = None) -> pd.DataFrame:
    r = _rng(seed)
    policy = r.choice(["Health", "Life", "Motor", "Home", "Travel"], n)
    age = r.integers(18, 82, n)
    premium = r.normal(2600, 1500, n).clip(300, 12000)
    coverage = r.normal(500000, 260000, n).clip(50000, 2000000)
    claim = r.uniform(0, 1, n) < 0.31
    claim_amount = np.where(claim, r.normal(coverage * 0.12, coverage * 0.05).clip(500, coverage), 0)
    return pd.DataFrame({"Policyholder_ID": np.arange(20001, 20001+n), "Policy_Type": policy, "Age": age, "Annual_Premium": premium.round(2), "Coverage_Amount": coverage.round(2), "Claim_Made": claim, "Claim_Amount": claim_amount.round(2), "Claim_Status": np.where(claim, r.choice(["Approved", "Pending", "Rejected"], n), "Not Filed"), "Fraud_Score": r.beta(2, 14, n).round(4), "Renewal_Status": r.choice(["Renewed", "Due", "Lapsed"], n, p=[0.72, 0.18, 0.10])})


def healthcare(n: int, seed: int | None = None) -> pd.DataFrame:
    r = _rng(seed)
    ages = r.integers(1, 91, n)
    diagnosis = r.choice(["Hypertension", "Diabetes", "Asthma", "Cardiac", "No Major Condition", "Migraine"], n)
    stay = r.integers(1, 15, n)
    visits = r.integers(1, 9, n)
    cost = r.normal(6500 + visits * 850 + stay * 1500, 2200, n).clip(250, 80000)
    return pd.DataFrame({"Patient_ID": np.arange(30001, 30001+n), "Age": ages, "Diagnosis": diagnosis, "Length_of_Stay_Days": stay, "Annual_Visits": visits, "Lab_Result_Score": r.normal(78, 12, n).clip(25, 100).round(2), "Treatment_Cost": cost.round(2), "Insurance_Covered": r.choice([True, False], n, p=[0.78, 0.22]), "Readmission_Risk": r.beta(2, 8, n).round(4), "Discharge_Status": r.choice(["Recovered", "Stable", "Follow-up", "Transferred"], n, p=[0.45,0.35,0.17,0.03])})


def hr(n: int, seed: int | None = None) -> pd.DataFrame:
    r = _rng(seed)
    dept = r.choice(["Engineering", "Sales", "Finance", "Human Resources", "Operations", "Marketing"], n)
    experience = r.integers(0, 31, n)
    salary = r.normal(55000 + experience * 1800, 14000, n).clip(22000, 220000)
    performance = r.normal(72 + experience * 0.15, 12, n).clip(20, 100)
    return pd.DataFrame({"Employee_ID": np.arange(40001, 40001+n), "Department": dept, "Age": r.integers(21, 65, n), "Experience_Years": experience, "Salary": salary.round(2), "Performance_Score": performance.round(2), "Training_Hours": r.integers(0, 121, n), "Attendance_Rate": r.uniform(0.72, 1, n).round(4), "Attrition_Risk": r.beta(2, 9, n).round(4), "Employment_Status": r.choice(["Active", "On Leave", "Terminated"], n, p=[0.86,0.09,0.05])})


def retail(n: int, seed: int | None = None) -> pd.DataFrame:
    r = _rng(seed)
    quantity = r.integers(1, 16, n)
    price = r.normal(85, 65, n).clip(5, 800)
    discount = r.choice([0, 0.05, 0.10, 0.15, 0.20, 0.30], n)
    revenue = quantity * price * (1-discount)
    return pd.DataFrame({"Transaction_ID": np.arange(50001, 50001+n), "Store_Region": r.choice(["North", "South", "East", "West", "Central"], n), "Product_Category": r.choice(["Electronics", "Fashion", "Grocery", "Furniture", "Beauty", "Sports"], n), "Quantity": quantity, "Unit_Price": price.round(2), "Discount_Rate": discount, "Revenue": revenue.round(2), "Payment_Method": r.choice(["Card", "Cash", "UPI", "Wallet"], n), "Customer_Rating": r.integers(1, 6, n), "Return_Status": r.choice(["Not Returned", "Returned"], n, p=[0.93, 0.07])})


def education(n: int, seed: int | None = None) -> pd.DataFrame:
    r = _rng(seed)
    attendance = r.uniform(0.55, 1, n)
    assignment = r.normal(68 + attendance * 18, 12, n).clip(20, 100)
    exam = r.normal(assignment * 0.65 + 25, 10, n).clip(20, 100)
    final = (attendance * 20 + assignment * 0.35 + exam * 0.45).clip(20, 100)
    return pd.DataFrame({"Student_ID": np.arange(60001, 60001+n), "Age": r.integers(16, 35, n), "Course": r.choice(["Computer Science", "Business", "Engineering", "Medicine", "Arts", "Law"], n), "Attendance_Rate": attendance.round(4), "Assignment_Score": assignment.round(2), "Exam_Score": exam.round(2), "Final_Score": final.round(2), "Fee_Status": r.choice(["Paid", "Pending", "Partial"], n, p=[0.68,0.20,0.12]), "Dropout_Risk": r.beta(2, 10, n).round(4), "Academic_Status": np.where(final >= 60, "Passed", "Needs Improvement")})


GENERATORS = {"Finance": finance, "Insurance": insurance, "Healthcare": healthcare, "HR": hr, "Retail": retail, "Education": education}


def get_domains() -> list[str]:
    return list(GENERATORS)


def generate_domain(domain: str, n: int, seed: int | None = None) -> pd.DataFrame:
    if domain not in GENERATORS:
        raise ValueError(f"Unknown domain: {domain}")
    return GENERATORS[domain](n=n, seed=seed)
