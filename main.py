import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

n = 5000

campaign = rng.choice(
    ["A", "B"],
    size=n
)

probability = np.where(
    campaign == "A",
    0.12,
    0.16
)

converted = rng.binomial(
    n=1,
    p=probability
)

order_value = rng.normal(
    loc=80,
    scale=20,
    size=n
)

order_value = np.maximum(
    order_value, 0
)

revenue = np.where(
    converted == 1,
    order_value,
    0
).round(2)

df = pd.DataFrame({
    "Campaign": campaign,
    "Converted": converted,
    "Revenue": revenue
})

print(df.head(10))
print(df.shape)
print(df.describe())

print()
print()

print(df.isnull().sum())

print(df.dtypes)

print(df["Campaign"].value_counts())

print(df["Converted"].value_counts())

print()
print()

summary = df.groupby("Campaign").agg(
    Visitors=("Converted", "size"),
    Purchases=("Converted", "sum"),
    Conversion_Rate=("Converted", "mean"),
    Total_Revenue=("Revenue", "sum"),
    Revenue_per_Visitor=("Revenue", "mean")
)

print(summary.round(4))


print()
print()

summary["Conversion_Rate"].mul(100).plot(
    kind="bar",
    color=["royalblue", "seagreen"]
)

plt.title("Campaign Conversion Rates")
plt.ylabel("Conversion Rate (%)")
plt.xlabel("Marketing Campaign")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.show()

print()
print()

a = summary.loc["A"]
b = summary.loc["B"]

p_a = a["Conversion_Rate"]
p_b = b["Conversion_Rate"]

difference = p_b - p_a

improvement = difference / p_a * 100

print("Absolute difference:", difference)
print("Relative improvement:", improvement)

print()
print()

n_a = a["Visitors"]
n_b = b["Visitors"]

se = np.sqrt(
    p_a * (1 - p_a) / n_a
    +
    p_b * (1 - p_b) / n_b
)

ci = stats.norm.interval(
    0.95,
    loc=difference,
    scale=se
)

print("95% Confidence Interval:", ci)

print()
print()

pooled = (
    a["Purchases"] + b["Purchases"]
) / (n_a + n_b)

z_score = difference / np.sqrt(
    pooled * (1 - pooled)
    * (1/n_a + 1/n_b)
)

p_value = stats.norm.sf(z_score)

print("Z-score:", z_score)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject the null hypothesis")
else:
    print("Fail to reject H0")



