"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Julie Calderin
Date:   December 6th 2026

Business Questions:
  1. Overall, do profits from good loans cover the losses from defaults?
  2. Which industry has the highest default rate, and how much did those defaults cost the bank?
  3. How does the default rate change as credit scores go down?
  4. Does the bank charge high enough interest rates to cover the risk?

AI Disclosure: [What, if anything, you used AI for]
""" 
# I used claude to help fix an erroer that would pop up within the terminal, and checked the code when finishng a section to make sure I didnt miss anything. 

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)

# ── 1. LOAD & INSPECT ─────────────────────────────────────────
print("Raw shape:", df.shape)

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Column types ---")
df.info()

print("\n--- Missing values per column ---")
print(df.isnull().sum())

print("\n--- Number summary ---")
print(df.describe())

print("\n--- Exact duplicate rows ---")
print(df.duplicated().sum())

print("\n--- Industry values ---")
print(df["Industry"].value_counts())

print("\n--- Region values ---")
print(df["Region"].value_counts(dropna=False))

print("\n--- Loan Status values ---")
print(df["Loan Status"].value_counts())
print("\n--- Dates that don't look like YYYY-MM-DD ---")
dates = df["Application Date"]
odd_dates = dates[~dates.fillna("").str.match(r"^\d{4}-\d{2}-\d{2}$")]
print(odd_dates.value_counts(dropna=False))

print("\n--- Which loan statuses have negative profit? ---")
print(df[df["Profit"].str.startswith("-")]["Loan Status"].value_counts())

# ── DATA QUALITY ISSUES (M13) ─────────────────────────────────
# 1. Column names:     The column names have spaces and capital letters which makes it akwatd to type in code.
# 2. Money as text:    The columns are; Loan Amount and Profit. The are stored as text with a $ and commas, and you wouldnt be able to do math on them unitl they are converted into numbers.
# 3. Dates:            The Appilcation Date is stored as atext, and not as date 30 blank. There are 16 junk vales such as; unknown, pending, TBD, and 00/00/0000. And there are also 53 real dates that were typed a different way like 03/25/2025 or March 29 2025.
# 4. Negative values:  The Profit column is writen like -$84,596.43, and alll 521 negetives are default loans. But since tehy are the bank losses, and not misstakes you would keep them.
# 5. Industry typos:   It shows eight industrys but shows about 44 verisons, the wrong capitals like retail, and RETAIL and extra spaces. And two missspalling are Resturants (line 41) and constrction (line 24).
# 6. Missing values:   The text column with missing values is Region with 128 blank and Number columns would be Credit Score with 91 blank.
# 7. Duplicates:       There were 40 excact duplicate rows, and for a bank that would mean the smae loan was entered twice which would double count the money.
# 8. Impossible value: The column with Employees, as the max is 9999. I found it with describe(), as 75 ercent of businesses have about 23 or less employees. And 9999 is a place holder number, not a real business. And 24 businesses show 0 employees.


# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names: lowercase, underscores instead of spaces
# Reason: "loan_amount" more safer to type than "Loan Amount"
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: A duplicate is the same loan entered twice, which double-counts the principal and profit or loss.
df = df.drop_duplicates()

# Convert money columns from text ("$56,500.00") to numbers
# Reason: Monetary values must be converted from text to numbers before they can be added or averaged.
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Keep negative profit values
# Reason: Negative values represent actual financial losses from defaulted loans rather than data entry errors; removing them would artificially conceal the bank's losses.

# Parse application_date into real dates
# format="mixed" also reads "03/25/2025" and "March 29 2025"
# errors="coerce" turns junk (TBD, pending, unknown, 00/00/0000) into NaT
# Reason: Rows with missing dates should be retained because date values are not required to evaluate profit or default rates, and deleting them would discard legitimate loan records.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)

# Fix industry typos: spaces and capitals first, then the 2 misspellings
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Fill blank regions with "Unknown"
# Reason: Retain this record because it represents real funds and a valid loan outcome.
# but don't guess which region it belongs to
df["region"] = df["region"].fillna("Unknown")

# Leave blank credit scores as blank
# Reason: void estimating missing scores, as guessing would misclassify these loans into the wrong risk group.
# group. pandas skips blanks automatically when averaging.

# Remove impossible employee counts
# Reason: 9999 is a placeholder,and not a real small business number tat could eb realistic
# (75% of businesses have 23 or fewer employees).
# 0 employees is kept: an owner-only business can still take a loan.
df = df[df["employees"] != 9999]

# ── CHECK THE CLEANING WORKED ────────────────────────────────
print("\nClean shape:", df.shape)
df.info()
print(df["industry"].value_counts())
print(df.describe())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# True/False column: did this loan default?
# Reason: makes it easy to split good loans from defaults and to
# calculate default rates (the average of True/False = the % that are True)
df["defaulted"] = df["loan_status"] == "Default"

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

print("\nLoans by status:")
print(df["loan_status"].value_counts())

print("\nTotal profit by industry:")
print(df.groupby("industry")["profit"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Overall, do profits from good loans cover the losses
# from defaults?

good_profit = df.loc[~df["defaulted"], "profit"].sum()
default_loss = df.loc[df["defaulted"], "profit"].sum()
net = df["profit"].sum()

print("\n=== Question 1 ===")
print(f"Profit from good loans:  ${good_profit:,.0f}")
print(f"Losses from defaults:    ${default_loss:,.0f}")
print(f"Net result:              ${net:,.0f}")
print(f"Default rate:            {df['defaulted'].mean():.1%}")

# Chart: three bars, profit vs. losses vs. net, in millions
labels = ["Profit from\ngood loans", "Losses from\ndefaults", "Net result"]
values = [good_profit / 1e6, default_loss / 1e6, net / 1e6]
colors = ["seagreen", "firebrick", "gray"]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, values, color=colors)
plt.axhline(0, color="black", linewidth=0.8)
for bar, v in zip(bars, values):
    text = f"${v:,.1f}M" if v >= 0 else f"-${-v:,.1f}M"
    plt.text(bar.get_x() + bar.get_width() / 2, v, text,
             ha="center", va="bottom" if v > 0 else "top", fontsize=11)
plt.title("Default Losses Wipe Out All Profit From Good Loans")
plt.xlabel("Loan outcome")
plt.ylabel("Total profit or loss (millions of $)")
plt.ylim(-32, 32)
plt.tight_layout()
plt.savefig("charts/q1_profit_vs_losses.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The answer is no, the reason why is good loans eanred about 25.9 million dollars while defualt loans lost 27.1 million dollars, meaning that teh result is a net loss of 1.1 million dollars.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Which industry has the highest default rate, and how much
# did those defaults cost the bank?

industry = df.groupby("industry").agg(
    loans=("loan_id", "count"),
    defaults=("defaulted", "sum"),
    default_rate=("defaulted", "mean"),
    net_profit=("profit", "sum"),
)
# Money lost only on the loans that defaulted, per industry
industry["default_loss"] = df[df["defaulted"]].groupby("industry")["profit"].sum()
industry["default_rate"] = industry["default_rate"] * 100   # turn into %
industry = industry.sort_values("default_rate", ascending=False)

print("\n=== Question 2 ===")
print(industry.round(1))

# Chart: horizontal bars, highest default rate on top, Restaurants in red
plot_data = industry.sort_values("default_rate")
colors = ["firebrick" if name == "Restaurants" else "steelblue"
          for name in plot_data.index]
overall = df["defaulted"].mean() * 100

plt.figure(figsize=(9, 5))
bars = plt.barh(plot_data.index, plot_data["default_rate"], color=colors)
for bar, v in zip(bars, plot_data["default_rate"]):
    plt.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
             va="center", fontsize=10)
plt.axvline(overall, color="gray", linestyle="--", linewidth=1)
plt.text(overall + 0.3, -0.6, f"Overall: {overall:.1f}%", color="gray", fontsize=9)
plt.title("Restaurants Default Almost 4x as Often as Healthcare")
plt.xlabel("Default rate (% of loans)")
plt.ylabel("Industry")
plt.xlim(0, 24)
plt.tight_layout()
plt.savefig("charts/q2_default_rate_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The data shows that restaurants have the highest deafault rate. 
# As their rate is about 19.8 percent compared with 5 percent for healthcare and 10.4 percent overall.
# It costs the restaurant about 8 million dollars which is 29 percent of all default lossses. 
# So if the restaurants lose 4.6 million dollars net, this is more than the whole portfolios loss of 1.1 million dollars.
# So in conculsion without restaurants the bank would be profitable.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: How does the default rate change as credit scores go down?

# Group credit scores into 5 bands so the pattern is easy to see
# (loans with a blank credit score are left out of this question)
band_order = ["Under 600", "600-649", "650-699", "700-749", "750+"]
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 599, 649, 699, 749, 900],
    labels=band_order,
)

credit = df.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
)
credit["default_rate"] = credit["default_rate"] * 100   # turn into %

print("\n=== Question 3 ===")
print(credit.round(1))
print("Loans with no credit score (left out):", df["credit_score"].isna().sum())

# Chart: one bar per credit band, lowest scores on the left
plt.figure(figsize=(8, 5))
bars = plt.bar(credit.index.astype(str), credit["default_rate"], color="steelblue")
for bar, v in zip(bars, credit["default_rate"]):
    plt.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}%",
             ha="center", fontsize=11)
plt.title("Default Rate Climbs Sharply as Credit Scores Drop")
plt.xlabel("Credit score band")
plt.ylabel("Default rate (% of loans)")
plt.ylim(0, 32)
plt.tight_layout()
plt.savefig("charts/q3_default_rate_by_credit_score.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The trend is as credit scores go down the default rate goes up in every band. 
# As a result we see that 3.3 percent for scores of 750+ vs. 27.3 percent for scores under 600,
# so the under 600 borrowers are defualted about eight times as often.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Question: Does the bank charge high enough interest rates to cover
# the risk? (uses the credit_band column made in Question 3)

pricing = df.groupby("credit_band", observed=True).agg(
    avg_interest_rate=("interest_rate", "mean"),
    default_rate=("defaulted", "mean"),
    net_profit=("profit", "sum"),
    avg_profit_per_loan=("profit", "mean"),
)
pricing["default_rate"] = pricing["default_rate"] * 100   # turn into %

print("\n=== Question 4 ===")
print(pricing.round(1))

# Compare the two sides of the 700 line
below_700 = df.loc[df["credit_score"] < 700, "profit"].sum()
above_700 = df.loc[df["credit_score"] >= 700, "profit"].sum()
print(f"Net profit, scores below 700: ${below_700:,.0f}")
print(f"Net profit, scores 700+:      ${above_700:,.0f}")

# Chart: net profit per credit band (red = loss, green = profit),
# with each band's average interest rate written on the bar
values = pricing["net_profit"] / 1e6
colors = ["firebrick" if v < 0 else "seagreen" for v in values]

plt.figure(figsize=(9, 5.5))
bars = plt.bar(pricing.index.astype(str), values, color=colors)
plt.axhline(0, color="black", linewidth=0.8)
for bar, v, rate in zip(bars, values, pricing["avg_interest_rate"]):
    money = f"${v:,.1f}M" if v >= 0 else f"-${-v:,.1f}M"
    y = v + 0.15 if v >= 0 else v - 0.15
    plt.text(bar.get_x() + bar.get_width() / 2, y,
             f"{money}\n(avg rate {rate:.1f}%)",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=10)
plt.title("Higher Interest Rates Don't Cover the Risk Below a 700 Credit Score")
plt.xlabel("Credit score band")
plt.ylabel("Total net profit or loss (millions of $)")
plt.ylim(-3.6, 3.4)
plt.tight_layout()
plt.savefig("charts/q4_profit_by_credit_score.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: No, this does not apply for borrowers with a score below 700, as the bank charges 14.4 percent more for scores under 600 while only charging 7.2 percent for scores over 750.
# But losses still win as the the interest rate only doubles while defaults go up about 8 times.
# So as a result every band at 700 makes more money while below a 700 score loses money.


# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")