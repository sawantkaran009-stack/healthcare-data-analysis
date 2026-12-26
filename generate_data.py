"""Creates synthetic (not real) patient data with a few deliberate data-quality problems."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
Path("data").mkdir(exist_ok=True)

n = 300
patients = pd.DataFrame({
    "PatientID": [f"P{i:04d}" for i in range(1, n + 1)],
    "Age": rng.integers(1, 86, n).astype(float),
    "Gender": rng.choice(["Male", "Female", "male", "FEMALE"], n, p=[.46, .46, .04, .04]),
    "City": rng.choice(["Pune", "Mumbai", "Nashik", "Nagpur", "Satara"], n, p=[.4, .25, .15, .12, .08]),
    "RegistrationDate": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), "D"),
})

m = 1200
weights = rng.gamma(1.2, 1, n)
departments = ["General Medicine", "Cardiology", "Orthopedics", "Pediatrics", "Dermatology"]
appointments = pd.DataFrame({
    "AppointmentID": [f"A{i:05d}" for i in range(1, m + 1)],
    "PatientID": rng.choice(patients["PatientID"], m, p=weights / weights.sum()),
    "AppointmentDate": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, m), "D"),
    "Department": rng.choice(departments, m, p=[.34, .18, .18, .16, .14]),
    "Status": rng.choice(["Completed", "No-Show", "Cancelled"], m, p=[.79, .13, .08]),
})

# Pediatrics is only for patients under 18
age = appointments["PatientID"].map(patients.set_index("PatientID")["Age"])
child = age < 18
appointments.loc[child, "Department"] = rng.choice(
    ["Pediatrics", "Dermatology", "Orthopedics"], child.sum(), p=[.8, .1, .1])
appointments.loc[~child, "Department"] = rng.choice(
    ["General Medicine", "Cardiology", "Orthopedics", "Dermatology"], (~child).sum(), p=[.4, .22, .22, .16])
# Missing ages only for adults, so median filling stays consistent with department
adults = patients.index[patients["Age"] >= 18]
patients.loc[rng.choice(adults, 12, replace=False), "Age"] = np.nan

done = appointments[appointments["Status"] == "Completed"]
base = {"General Medicine": 700, "Cardiology": 2500, "Orthopedics": 1900,
        "Pediatrics": 800, "Dermatology": 1100}
k = len(done)
billing = pd.DataFrame({
    "BillID": [f"B{i:05d}" for i in range(1, k + 1)],
    "AppointmentID": done["AppointmentID"].values,
    "Amount": (done["Department"].map(base).values * rng.lognormal(0, .35, k)).round(2),
    "PaymentStatus": rng.choice(["Paid", "Pending", "Insurance Claim"], k, p=[.72, .11, .17]),
    "PaymentMethod": rng.choice(["UPI", "Cash", "Card", "Insurance"], k, p=[.45, .2, .2, .15]),
})
billing.loc[billing["PaymentStatus"] == "Insurance Claim", "PaymentMethod"] = "Insurance"
billing.loc[rng.choice(k, 15, replace=False), "Amount"] = np.nan
billing.loc[rng.choice(k, 5, replace=False), "Amount"] *= -1

patients = pd.concat([patients, patients.sample(5, random_state=1)])
appointments = pd.concat([appointments, appointments.sample(8, random_state=2)])
patients.to_csv("data/patients.csv", index=False)
appointments.to_csv("data/appointments.csv", index=False)
billing.to_csv("data/billing.csv", index=False)
