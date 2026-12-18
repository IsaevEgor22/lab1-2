import numpy as np
import pandas as pd

print("Задача 1")
s = pd.Series([10, 20, 30, 40, 50], index=["a", "b", "c", "d", "e"])
print(s)

data = {
    "name": ["Alice", "Bob", "Charlie", "David", "Eve", "Frank", "Grace"],
    "department": ["IT", "HR", "IT", "Sales", "IT", "HR", "Legal"],
    "salary": [80000, 60000, np.nan, 72000, 95000, 65000, np.nan],
    "bonus": [5000, np.nan, 7000, 4000, np.nan, 3000, 2000],
    "hire_date": [
        "2021-01-15",
        "2020-03-10",
        "2022-07-01",
        "2019-11-20",
        "2023-02-05",
        "2021-08-12",
        "2022-10-01",
    ],
}
df = pd.DataFrame(data)
print(df.head(3))
print(df.tail(3))
df.info()
print(df.describe())

print("Задача 2")
print(df.loc[df["department"] == "IT", ["name", "salary"]])
print(df.iloc[:3, :2])
print(df[df["salary"] > 70000])
df["total_comp"] = df["salary"] + df["bonus"].fillna(0)
df = df.drop(columns=["hire_date"])
print(df)

print("Задача 3")
print(df.isna().sum())
df["salary"] = df["salary"].fillna(df.groupby("department")["salary"].transform("mean"))
df["bonus"] = df["bonus"].fillna(0)
df = df.dropna(subset=["salary"])
df["total_comp"] = df["salary"] + df["bonus"]
print(df)

print("Задача 4")
print(df.groupby("department")["salary"].mean())
print(
    df.groupby("department").agg(
        avg_salary=("salary", "mean"),
        max_bonus=("bonus", "max"),
        emp_count=("name", "count"),
    )
)
pivot = pd.pivot_table(df, index="department", values="salary", aggfunc="mean")
print(pivot)
print(df.groupby("department")["salary"].mean().sort_values(ascending=False))

print("Задача 5")
managers = pd.DataFrame(
    {
        "department": ["IT", "HR", "Sales"],
        "manager": ["Ivan", "Olga", "Petr"],
    }
)
df = pd.merge(df, managers, on="department", how="left")
new_row = pd.DataFrame(
    [
        {
            "name": "Helen",
            "department": "IT",
            "salary": 85000.0,
            "bonus": 6000.0,
            "total_comp": 91000.0,
            "manager": "Ivan",
        }
    ]
)
df = pd.concat([df, new_row], ignore_index=False)
df = df.reset_index(drop=True)
print(df)

print("Задача 6")
print(df.nlargest(3, "total_comp"))
print(df.groupby("department")[["salary", "bonus"]].mean())
print(df.groupby("department")["salary"].apply(lambda x: (x > 75000).mean()))