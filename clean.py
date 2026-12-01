#ISM2411 Lab 14 - Clean a Messy Sales CSV

# Daniel Souza 

# Self Assessment

#Q1: Which of the three cleaning decisions — drop, fill, or flag — feels most 
# ambiguous to you? #What additional information would you want before making 
# that call on real data? Filling is the one that is most ambiguous to me. Filling
# missing quantities with the average #invents a number that nobody actually recorded,
# and a wrong guess changes revenue totals. 
# #Before doing this on real data I would want to know why the values are missing 
# (a system #glitch, a data-entry habit, or a real zero) and how revenue will be used, 
# so I could decide #whether a fill, a drop, or a flag column is the safest option.

#2. Look at your comments. If someone who didn't know the dataset read your 
# script, would #they understand why you made each decision? I wrote each comment 
# to give the reason for the decision, such as why rows without an order ID 
# or date are dropped, why the 9,999 quantities are removed but negative revenues
# are kept, and why customer_id is left blank instead of filled. Someone who
# has never seen this dataset should be able to follow the reasoning without asking me.

#3. After running describe(), what is the most important thing you noticed about
# this dataset that #you did not expect when you first loaded it?
#I didn't in the slightest expect how badly a few bad values would skew the statistics. 
# The mean #quantity was far above the median because of the 9,999 placeholders, and
#revenue had a large gap between mean and median plus real negative values from returns. 
# It #showed me that headline numbers like the mean can be misleading until the data is cleaned 
# #and not every odd value is an error.

import pandas as pd

print("=== Exercise 1: Inspect ===")
df = pd.read_csv("data/messy_sales.csv")
df.info()
print(df.isnull().sum())
# DATA QUALITY ISSUES OBSERVED:
# 1. Unit Price is dtype object (text) because values look like "$1,299.00" and
#    some returns look like "-$45.00"; it needs to be float.
# 2. Order Date is dtype object and has mixed formats ("2025-01-05", "01/11/2025",
#    "February 10 2025") plus junk like "TBD", "unknown" and "00/00/0000".
# 3. Quantity Sold is float64 instead of int, with about 2% missing (94 rows),
#    and it contains 9,999 values that look like placeholders.
# 4. Missing values: Customer ID about 7.5% (362), Region about 2.3% (111),
#    Order ID 31 rows, Order Date 25 rows.
# 5. There are duplicate rows (checked in Exercise 5).

print("\n=== Exercise 2: Standardize column names ===")
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns.tolist())

print("\n=== Exercise 3: Handle missing values ===")
print("Shape before:", df.shape)
# Drop rows with no order_id or order_date: without them a row cannot be
# identified or placed in time, so it is not usable for sales analysis.
df = df.dropna(subset=["order_id", "order_date"])
print("Shape after dropping missing order_id/order_date:", df.shape)

# Fill missing quantity_sold with the column mean (the lab's rule for numeric
# columns with few missing values, here about 2%). The mean excludes the 9,999
# placeholder values, which are errors that would otherwise inflate the average.
real_quantities = df.loc[df["quantity_sold"] != 9999, "quantity_sold"]
df["quantity_sold"] = df["quantity_sold"].fillna(real_quantities.mean())

# Fill missing region with "Unknown" so those orders stay in the data and show up
# as their own group instead of being silently excluded from region totals.
df["region"] = df["region"].fillna("Unknown")

# customer_id is left blank on purpose. About 7.5% is missing, it is not needed
# for revenue, and a fake ID like "Unknown" would wrongly look like one customer.
print(df.isnull().sum())

print("\n=== Exercise 4: Fix types ===")
# format="mixed" lets pandas read each date in its own format, so real dates
# like 03/14/2025 and "March 5 2025" are kept. Only true junk becomes NaT.
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce", format="mixed")
print("Dates that became NaT:", df["order_date"].isna().sum())
# A row with no usable date is as unusable as one with a missing date, so drop it.
df = df.dropna(subset=["order_date"])

# Remove ""andthousands","so"1,299.00" -> 1299.0 and "-$45.00" -> -45.0.
df["unit_price"] = (
    df["unit_price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
)
df["quantity_sold"] = df["quantity_sold"].round().astype(int)
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
print(df.dtypes)

print("\n=== Exercise 5: Check duplicates ===")
dupes = df.duplicated().sum()
print("Duplicate rows:", dupes)
print("Shape before:", df.shape)
df = df.drop_duplicates()
print("Shape after:", df.shape)

print("\n=== Exercise 6: Describe ===")
print(df.describe())
# SUSPICIOUS STATISTICS:
# 1. quantity_sold max is 9,999 while the median is only about 3. Business
#    explanation: someone typed 9,999 as a placeholder or "unknown" code. A real
#    order would not be that large, so this is an error. It also creates the
#    absurd revenue max (about $59,994) because 9,999 gets multiplied by price.
# 2. revenue has a negative minimum. Business explanation: these are returns,
#    where money went back to customers. They are real transactions, so I keep
#    them, and they correctly reduce total sales.
# 3. revenue mean is far above the median. Business explanation: most orders
#    are small, but a few big-ticket items (high unit price times high quantity)
#    pull the mean up, so the median describes a typical order better.
# 4. Some quantity_sold values are 0, which gives $0 revenue. They are likely
#    cancelled orders, so I keep them rather than guess.
# ACTION: drop the 9,999 rows because they are clearly placeholders, not orders.
print("Rows with quantity_sold == 9999:", (df["quantity_sold"] == 9999).sum())
df = df[df["quantity_sold"] != 9999]
print("Shape after removing placeholders:", df.shape)

print("\n=== Exercise 7: Save ===")
df.to_csv("data/clean_sales.csv", index=False)
check = pd.read_csv("data/clean_sales.csv")
check.info()    # order_date comes back as text: a CSV has no date type
check = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
check.info()    # now order_date is datetime64
print("Final shape:", check.shape)
