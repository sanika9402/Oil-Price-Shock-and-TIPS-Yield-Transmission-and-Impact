
import pandas as pd
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.api import VAR

# -----------------------------
# 1) LOAD AND CLEAN DATA
# -----------------------------
df = pd.read_excel("Micro_Chain_data.xlsx", sheet_name="Sheet1")



# Rename columns for clarity
df = df.rename(columns={
    "observation_date": "Date",
    "Brent_Ret": "Brent",
    "TIPS_Ret": "TIPS",
    "CPI_Ret": "CPI"
})

# Set Date as index
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").set_index("Date")

# -----------------------------
# 2) COMPUTE MONTHLY % CHANGES
# -----------------------------
df["Brent_chg"] = df["Brent"].pct_change()
df["CPI_chg"] = df["CPI"].pct_change()
df["TIPS_chg"] = df["TIPS"].diff()  
df = df.dropna()

print("\nData Preview:")
print(df.head())

# -----------------------------
# 3) ADF STATIONARITY CHECK
# -----------------------------
def adf_test(series, name):
    result = adfuller(series.dropna())
    print(f"\nADF Test for {name}: p-value = {result[1]:.4f}")
    if result[1] < 0.05:
        print("✅ Stationary")
    else:
        print("❌ Not Stationary")

adf_test(df["Brent_chg"], "Brent_chg")
adf_test(df["CPI_chg"], "CPI_chg")
adf_test(df["TIPS_chg"], "TIPS_chg")

# -----------------------------
# 4) Granger: Brent → CPI
# -----------------------------
pair1 = df[["CPI_chg", "Brent_chg"]]  
model1 = VAR(pair1)
lag1 = model1.select_order(6).bic  
lag1 = max(1, lag1)

print(f"\nOptimal lag for Brent → CPI = {lag1}")

print("\nGranger Test: Does Brent cause CPI?")
grangercausalitytests(pair1, maxlag=lag1, verbose=True)

# -----------------------------
# 5) Granger: CPI → TIPS
# -----------------------------
pair2 = df[["TIPS_chg", "CPI_chg"]]
model2 = VAR(pair2)
lag2 = model2.select_order(6).bic
lag2 = max(1, lag2)

print(f"\nOptimal lag for CPI → TIPS = {lag2}")

print("\nGranger Test: Does CPI cause TIPS?")
grangercausalitytests(pair2, maxlag=lag2, verbose=True)

print("\n✅ Analysis Complete — Check p-values in the printed results.")
print("If p-value < 0.05 → Significant causality at that lag.")