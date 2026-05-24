# -*- coding: utf-8 -*-
"""
SBA Final Project — Main Workflow Lab Template

How to use it:
1. Run the early setup blocks together.
2. Use the EDA and feature blocks to explore your own ideas.
3. When a feature becomes part of the shared model, add it to df_model and register it in
   numeric_cols or categorical_cols.
4. Each teammate works inside their assigned model block.
5. We compare everyone with the same validation scoreboard.
6. Set model = True to run, for example:
    RUN_TREE_MODELS = True

Important notes:
- Your private EDA variables can have any names.
- The shared model only reads these names:
    df_model
    y
    amount
    numeric_cols
    categorical_cols
    X_train, X_valid, X_test
    y_train, y_valid, y_test
    amount_train, amount_valid, amount_test
    preprocess_scaled, preprocess_tree

That means you have freedom while exploring, but our final model still follows the rules above.

Dataset expected in this folder:
SBAnational.csv
"""

#%% 1. Import libraries

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    brier_score_loss,
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

RANDOM_STATE = 1
DATA_PATH = "/Users/chuhongminh/Downloads/SBAnational.csv"

# Keep this True while learning / debugging.
# For the final full run, change it to False.
USE_WORKING_SAMPLE = True
WORKING_SAMPLE_N = 50000

THEORETICAL_DEFAULT_THRESHOLD = 1 / 6

# Fill your name here when you run your own copy.
# This is just for notes / saved outputs. It does not affect the model.
OWNER_NAME = ""


#%% 2. Load data

DATA_PATH = "SBAnational.csv"
df_raw = pd.read_csv(DATA_PATH)

print("Rows, columns:", df_raw.shape)
print(df_raw.head())
print(df_raw.columns)


#%% 3. Create target and clean money columns

# y = 1 means default / charged off.
# y = 0 means paid in full.

# Always restart from df_raw so rerunning cells does not stack changes.
df = df_raw.copy()

print("MIS_Status distribution before cleaning:")
print(df["MIS_Status"].value_counts(dropna=False))

# Remove rows with missing target.
df = df[df["MIS_Status"].notna()].copy()

df["y"] = np.where(df["MIS_Status"] == "CHGOFF", 1, 0)

print("Target distribution:")
print(df["y"].value_counts())
print("Default rate:", df["y"].mean())

# Money columns are stored like "$60,000.00". Convert them to float.
money_cols = ["DisbursementGross", "GrAppv", "SBA_Appv", "BalanceGross", "ChgOffPrinGr"]

for col in money_cols:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
            .replace({"nan": np.nan, "": np.nan})
            .astype(float)
        )

print(df[[c for c in money_cols if c in df.columns]].head())


#%% 4. Optional working sample

# This keeps the file fast while we are learning.
# Stratify keeps the default/non-default ratio similar.

if USE_WORKING_SAMPLE:
    sample_n = min(WORKING_SAMPLE_N, len(df))

    if sample_n < len(df):
        df, _ = train_test_split(
            df,
            train_size=sample_n,
            random_state=RANDOM_STATE,
            stratify=df["y"],
        )

    df = df.sort_index().copy()
    print("Using working sample:", df.shape)
    print("Sample default rate:", df["y"].mean())
else:
    print("Using full dataset:", df.shape)


#%% 5. Leakage audit and modeling dataframe

# Question:
# Which columns would not be known when the bank is deciding whether to approve the loan?
# Remove those columns from X.

leakage_cols = [
    "MIS_Status",
    "ChgOffDate",
    "ChgOffPrinGr",
    "BalanceGross",
]

id_text_cols = [
    "LoanNr_ChkDgt",
    "Name",
    "City",
    "Zip",
    "Bank",
]

# DisbursementGross is used for profit calculation.
# Decide separately whether it should be used as a predictor. What do you think, explain your decision
USE_DISBURSEMENT_AS_PREDICTOR = False

df_model = df.drop(columns=leakage_cols + id_text_cols, errors="ignore").copy()

print("Model dataframe shape:", df_model.shape)
print(df_model.columns)

# Answer / notes:
#remove DisbursementGross, DisbursementDate and ApprovalFY



#%% 6. Part 1 EDA workspace — everyone does this first

# Rule:
# Use any variable names you want here.
# Your private EDA code will not affect the shared model unless you later create a column in df_model
# and register it in numeric_cols or categorical_cols.

# Required Part 1 output for everyone:
# 1. Three EDA observations
# 2. Two possible feature ideas
# 3. One leakage concern
# 4. Table and Visualization
# 5. One short interpretation for the bank. 


#%% 6A. Part 1 EDA — Owner: Hai An

# Questions to answer:
# - Which variables look useful before modeling?
# - Which feature ideas do you want to try?
# - Is there any leakage risk in your ideas?

# Write your EDA code here.

# ------------------------------------------------------------
# 1. Target distribution
# ------------------------------------------------------------

print("\n1. TARGET DISTRIBUTION")
target_table = df_model["y"].value_counts().rename(index={0: "Paid in Full", 1: "Default / Charged Off"})
target_rate = df_model["y"].value_counts(normalize=True).rename(index={0: "Paid in Full", 1: "Default / Charged Off"})

target_summary = pd.DataFrame({
    "count": target_table,
    "percentage": target_rate
})

print(target_summary)

# Visualization: target distribution
plt.figure(figsize=(6, 4))
target_summary["percentage"].plot(kind="bar", edgecolor="black")
plt.title("Loan Outcome Distribution")
plt.ylabel("Percentage")
plt.xlabel("Loan Status")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 2. EDA observation 1: Term and default
# ------------------------------------------------------------

print("\n2. DEFAULT RATE BY TERM GROUP")

df_model["term_group_temp"] = pd.cut(
    df_model["Term"],
    bins=[0, 36, 84, 120, 240, np.inf],
    labels=["<=36 months", "37-84 months", "85-120 months", "121-240 months", ">240 months"]
)

term_risk = df_model.groupby("term_group_temp")["y"].agg(["count", "mean"]).reset_index()
term_risk.columns = ["Term Group", "Loan Count", "Default Rate"]
term_risk["Default Rate"] = term_risk["Default Rate"].round(4)

print(term_risk)

# Visualization: default rate by term group
plt.figure(figsize=(8, 5))
plt.bar(term_risk["Term Group"], term_risk["Default Rate"], edgecolor="black")
plt.title("Default Rate by Loan Term Group")
plt.ylabel("Default Rate")
plt.xlabel("Term Group")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 3. EDA observation 2: SBA guarantee portion and default
# ------------------------------------------------------------

print("\n3. DEFAULT RATE BY SBA GUARANTEE PORTION")

df_model["portion_temp"] = df_model["SBA_Appv"] / df_model["GrAppv"]
df_model["portion_temp"] = df_model["portion_temp"].replace([np.inf, -np.inf], np.nan)

df_model["portion_group_temp"] = pd.cut(
    df_model["portion_temp"],
    bins=[0, 0.5, 0.75, 0.9, 1.0],
    labels=["<=50%", "51-75%", "76-90%", "91-100%"],
    include_lowest=True
)

portion_risk = df_model.groupby("portion_group_temp")["y"].agg(["count", "mean"]).reset_index()
portion_risk.columns = ["SBA Guarantee Portion", "Loan Count", "Default Rate"]
portion_risk["Default Rate"] = portion_risk["Default Rate"].round(4)

print(portion_risk)

# Visualization: default rate by SBA guarantee portion
plt.figure(figsize=(8, 5))
plt.bar(portion_risk["SBA Guarantee Portion"].astype(str), portion_risk["Default Rate"], edgecolor="black")
plt.title("Default Rate by SBA Guarantee Portion")
plt.ylabel("Default Rate")
plt.xlabel("SBA Guarantee Portion")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 4. EDA observation 3: State risk
# ------------------------------------------------------------

print("\n4. TOP STATES BY DEFAULT RATE")

state_risk = (
    df_model.groupby("State")["y"]
    .agg(["count", "mean"])
    .reset_index()
)

state_risk.columns = ["State", "Loan Count", "Default Rate"]

# Avoid tiny states with too few observations
state_risk_filtered = state_risk[state_risk["Loan Count"] >= 100].copy()
state_risk_filtered = state_risk_filtered.sort_values("Default Rate", ascending=False)
state_risk_filtered["Default Rate"] = state_risk_filtered["Default Rate"].round(4)

print(state_risk_filtered.head(15))

# Visualization: top 10 risky states
top10_states = state_risk_filtered.head(10)

plt.figure(figsize=(9, 5))
plt.bar(top10_states["State"], top10_states["Default Rate"], edgecolor="black")
plt.title("Top 10 States by Default Rate")
plt.ylabel("Default Rate")
plt.xlabel("State")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 5. Extra table: business type and urban/rural
# ------------------------------------------------------------

print("\n5. DEFAULT RATE BY BUSINESS TYPE AND URBAN/RURAL")

business_location_table = pd.crosstab(
    df_model["NewExist"],
    df_model["UrbanRural"],
    values=df_model["y"],
    aggfunc="mean"
)

business_location_table = business_location_table.round(4)
print(business_location_table)


# ------------------------------------------------------------
# 6. Clean temporary columns
# ------------------------------------------------------------

df_model = df_model.drop(
    columns=["term_group_temp", "portion_temp", "portion_group_temp"],
    errors="ignore"
)


# ------------------------------------------------------------
# HAI AN NOTES
# ------------------------------------------------------------

# Hai An notes:

# 1. EDA observation:
#    The target variable is imbalanced. Most loans are paid in full, while a smaller portion
#    are charged off/defaulted. This means accuracy alone can be misleading, because a model
#    can look accurate by predicting most loans as paid. The team should compare models using
#    AUC, recall for defaults, and especially validation net profit.

# 2. EDA observation:
#    Loan term appears to be a useful predictor. Different term groups show different default
#    rates, which suggests that risk is not evenly distributed across loan maturity.
#    This supports using Term directly and possibly creating a RealEstate feature where
#    Term >= 240 months.

# 3. EDA observation:
#    SBA guarantee portion may contain useful risk information. The default rate changes across
#    different guarantee-ratio groups, suggesting that the relationship between SBA_Appv and
#    GrAppv can help explain loan risk better than using the raw dollar amounts alone.

# Feature ideas:
#    1. Portion = SBA_Appv / GrAppv. This captures the share of the loan guaranteed by SBA.
#    2. RealEstate = 1 if Term >= 240 months, else 0. Long-term loans may behave differently
#       and this is also used as a real-estate proxy.
#    3. same_state_bank = 1 if State == BankState, else 0. Local lenders may have better
#       information about borrowers.
#    4. NAICS_sector = first two digits of NAICS. This captures broad industry risk.
#    5. unguaranteed_amount = GrAppv - SBA_Appv. This captures the bank's exposure.

# Leakage concern:
#    Do not use MIS_Status, ChgOffDate, ChgOffPrinGr, or BalanceGross as predictors because
#    they are known only after the loan outcome. DisbursementGross should also be handled
#    carefully: in this workflow it is used for profit calculation, not as a default predictor.

# Lending interpretation:
#    The bank should not approve loans only based on whether the predicted class is paid/default.
#    It should estimate P(default), then approve loans only when the expected profit is positive.
#    Features such as Term, SBA guarantee portion, State, and UrbanRural can help separate safer
#    loans from higher-risk loans before building KNN and tree-based models.


#%% 6B. Part 1 EDA — Owner: Hai Anh

# Observation 1: Numeric feature distributions by Default Status
print("="*60)
print("OBSERVATION 1: Numeric Feature Distributions by Default Status")
print("="*60)

numeric_features = ["Term", "NoEmp", "GrAppv", "SBA_Appv", "CreateJob", "RetainedJob"]

for feat in numeric_features:
    if feat in df_model.columns:
        paid_median = df_model[df_model['y']==0][feat].median()
        default_median = df_model[df_model['y']==1][feat].median()
        print(f"\n{feat}:")
        print(f"  Paid loans (y=0) - median: {paid_median}")
        print(f"  Default loans (y=1) - median: {default_median}")

# ============================================
# EDA CODE - Business Type Analysis
# ==========================================

print("\n" + "="*60)
print("OBSERVATION 2: Default Rate by Business Type")
print("="*60)

new_exist_analysis = df_model.groupby("NewExist")["y"].agg(["count", "mean"])
new_exist_analysis.columns = ["Count", "Default Rate"]
print(new_exist_analysis)

# ============================================
# EDA CODE - Geographic Impact
# ==========================================

print("\n" + "="*60)
print("OBSERVATION 3: Geographic Impact (UrbanRural)")
print("="*60)

urban_analysis = df_model.groupby("UrbanRural")["y"].agg(["count", "mean"])
urban_analysis.columns = ["Count", "Default Rate"]
print(urban_analysis)

# ============================================
# VISUALIZATION 1: Boxplot of Loan Amount
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Boxplot 1: GrAppv by default status
df_model.boxplot(column="GrAppv", by="y", ax=axes[0])
axes[0].set_yscale("log")
axes[0].set_ylabel("Gross Approval Amount (log scale)", fontsize=10)
axes[0].set_xlabel("Default Status (0=Paid, 1=Default)", fontsize=10)
axes[0].set_title("Loan Amount Distribution by Default Status", fontsize=11, fontweight="bold")
axes[0].set_xticklabels(["Paid (0)", "Default (1)"])

# Boxplot 2: Term by default status
df_model.boxplot(column="Term", by="y", ax=axes[1])
axes[1].set_ylabel("Term (months)", fontsize=10)
axes[1].set_xlabel("Default Status (0=Paid, 1=Default)", fontsize=10)
axes[1].set_title("Loan Term Distribution by Default Status", fontsize=11, fontweight="bold")
axes[1].set_xticklabels(["Paid (0)", "Default (1)"])

plt.suptitle("")
plt.tight_layout()
plt.show()

# ============================================
# VISUALIZATION 2: Default Rate by Urban/Rural
# ==========================================

fig2, ax2 = plt.subplots(figsize=(8, 5))
urban_default = df_model.groupby("UrbanRural")["y"].mean().reset_index()
urban_default.columns = ["UrbanRural", "Default Rate"]
urban_default["UrbanRural"] = urban_default["UrbanRural"].map({0: "Rural", 1: "Urban", 2: "Unknown"})

colors = ["green", "red", "orange"]
bars = ax2.bar(urban_default["UrbanRural"], urban_default["Default Rate"], color=colors, edgecolor="black")
ax2.set_ylabel("Default Rate", fontsize=11)
ax2.set_xlabel("Area Type", fontsize=11)
ax2.set_title("Default Rate by Urban/Rural Status", fontsize=12, fontweight="bold")
ax2.set_ylim(0, 0.30)

# Add value labels on bars
for bar, rate in zip(bars, urban_default["Default Rate"]):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
             f"{rate:.2%}", ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.show()

# ============================================
# VISUALIZATION 3: Cross-tab Table
# ==========================================

fig3, ax3 = plt.subplots(figsize=(10, 4))
ax3.axis("tight")
ax3.axis("off")

# Create cross-tabulation of default rates
cross_tab = pd.crosstab(df_model["NewExist"], df_model["UrbanRural"], 
                         values=df_model["y"], aggfunc="mean")
cross_tab = cross_tab.round(3) * 100
cross_tab.columns = ["Rural", "Urban", "Unknown"]
cross_tab.index = ["Missing", "Existing", "New"]
cross_tab = cross_tab.fillna(0)

table = ax3.table(cellText=cross_tab.values,
                   colLabels=cross_tab.columns,
                   rowLabels=cross_tab.index,
                   cellLoc="center",
                   loc="center",
                   bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(11)
ax3.set_title("Default Rate (%) by Business Type and Location", 
              fontsize=12, fontweight="bold", pad=20)

plt.tight_layout()
plt.show()

# ============================================
# HAI ANH NOTES
# ==========================================

# Hai Anh notes:
# 1. EDA observation:
#    - Term: Default loans have median 50 months, LOWER than Paid loans (84 months) - REVERSE RELATIONSHIP
#    - GrAppv: Default loans borrow LESS ($50k) compared to Paid ($100k) - COUNTER-INTUITIVE
#    - NoEmp: Default businesses have FEWER employees (3 vs 5 employees)

# 2. EDA observation:
#    - NewExist: New businesses have highest default rate (18.91%), existing businesses 17.06%
#    - Difference between new and existing is small (~1.8%)

# 3. EDA observation:
#    - UrbanRural: Urban has default rate 24.34% - 3.5X HIGHER than Rural (6.99%)
#    - This is the largest difference among all variables

# Feature ideas:
#    1. Log transformations: log_GrAppv, log_SBA_Appv, log_NoEmp (due to skewed distribution)
#    2. Term transformations: term_squared, term_log to capture non-linear relationship
#    3. Ratio features: guarantee_ratio = SBA_Appv/GrAppv
#    4. Interaction features: urban_x_new = (UrbanRural==1) * (NewExist==2)
#    5. Loan per employee: GrAppv/(NoEmp+1)

# Leakage concern:
#    - DisbursementGross: Only known after disbursement, cannot use for prediction
#    - RetainedJob = 2 for default loans - check if this signals struggling businesses
#      (trying to retain jobs before default) - potential leakage

# Lending interpretation:
#    1. URBAN LOANS ARE 3.5X RISKIER: Need stricter underwriting for urban businesses,
#       require higher collateral or larger down payment (20-25% instead of 10%)
#    
#    2. SMALLER LOANS = HIGHER RISK: Don't assume small loans are safe,
#       evaluate business model rather than just loan amount
#    
#    3. SHORT TERM LOANS ARE DECEPTIVE: Shorter term (50 months) defaults more than longer term (84 months),
#       don't use raw Term in logistic regression, need term^2 or term_log
#    
#    4. MODEL RECOMMENDATION: Prioritize UrbanRural as key feature, use log transforms for monetary variables,
#       logistic regression with Ridge/Lasso regularization is suitable due to feature interactions

#%% 6C. Part 1 EDA — Owner: Huyen Anh

# Write your EDA code here.
# Focus idea: patterns that may require nonlinear models or interactions.
# Example only:
# huyen_anh_revline = df_model.groupby("RevLineCr")["y"].agg(["count", "mean"]).sort_values("mean", ascending=False)
# print(huyen_anh_revline.head(15))

# Huyen Anh notes:
# 1. EDA observation:
# 2. EDA observation:
# 3. EDA observation:
# Feature ideas:
# Leakage concern:
# Lending interpretation:


#%% 7. Shared feature engineering workspace

# Rule:
# If your feature should be used by the team, create it here with a stable column name.
# Then register the column in Block 8.

# Starter features from our teaching file are listed below.
# They are comments on purpose. Choose necessary features based on your reasoning. 

# 7.1 SBA guarantee portion
# df_model["Portion"] = df_model["SBA_Appv"] / df_model["GrAppv"]
# df_model["Portion"] = df_model["Portion"].replace([np.inf, -np.inf], np.nan).fillna(0)
# df_model["unguaranteed_ratio"] = 1 - df_model["Portion"]
# df_model["unguaranteed_amount"] = df_model["GrAppv"] - df_model["SBA_Appv"]

# 7.2 Job impact
# df_model["jobs_total"] = df_model["CreateJob"] + df_model["RetainedJob"]
# df_model["jobs_per_dollar"] = df_model["jobs_total"] / df_model["GrAppv"]
# df_model["jobs_per_dollar"] = df_model["jobs_per_dollar"].replace([np.inf, -np.inf], np.nan).fillna(0)

# 7.3 Same-state lender
# df_model["same_state_bank"] = np.where(df_model["State"] == df_model["BankState"], 1, 0)

# 7.4 Real-estate proxy
# df_model["RealEstate"] = np.where(df_model["Term"] >= 240, 1, 0)

# 7.5 Date / recession features
# for col in ["ApprovalDate", "DisbursementDate"]:
#     df_model[col] = pd.to_datetime(df_model[col], errors="coerce")
#
# recession_start = pd.Timestamp("2007-12-01")
# recession_end = pd.Timestamp("2009-06-30")
# df_model["estimated_maturity_date"] = df_model["DisbursementDate"] + pd.to_timedelta(df_model["Term"].fillna(0) * 30, unit="D")
# df_model["Recession"] = np.where(
#     (df_model["DisbursementDate"] <= recession_end) &
#     (df_model["estimated_maturity_date"] >= recession_start),
#     1,
#     0,
# )
# df_model["approval_year"] = df_model["ApprovalDate"].dt.year
# df_model["disbursement_year"] = df_model["DisbursementDate"].dt.year

# 7.6 NAICS sector
# df_model["NAICS_str"] = df_model["NAICS"].astype(str).str.replace(".0", "", regex=False).str.zfill(6)
# df_model["NAICS_sector"] = df_model["NAICS_str"].str[:2]

# 7.7 Clean LowDoc and RevLineCr
# def clean_yes_no(series):
#     cleaned = series.astype(str).str.strip().str.upper()
#     cleaned = cleaned.replace({
#         "Y": "Yes", "YES": "Yes", "1": "Yes",
#         "N": "No", "NO": "No", "0": "No",
#         "NAN": "Unknown", "": "Unknown",
#     })
#     cleaned = np.where(pd.Series(cleaned).isin(["Yes", "No"]), cleaned, "Unknown")
#     return cleaned
#
# df_model["LowDoc_clean"] = clean_yes_no(df_model["LowDoc"])
# df_model["RevLineCr_clean"] = clean_yes_no(df_model["RevLineCr"])

# 7.8 Log transforms
# for col in ["GrAppv", "SBA_Appv", "DisbursementGross", "NoEmp"]:
#     if col in df_model.columns:
#         df_model[f"log_{col}"] = np.log1p(df_model[col])

# 7.9 Interaction ideas
# df_model["RealEstate_x_Portion"] = df_model["RealEstate"] * df_model["Portion"]
# df_model["Recession_x_Portion"] = df_model["Recession"] * df_model["Portion"]
# df_model["Recession_x_RealEstate"] = df_model["Recession"] * df_model["RealEstate"]

# Add your own feature ideas below:

# 1. SBA guarantee portion
df_model["Portion"] = df_model["SBA_Appv"] / df_model["GrAppv"]
df_model["Portion"] = df_model["Portion"].replace([np.inf, -np.inf], np.nan).fillna(0)

df_model["unguaranteed_ratio"] = 1 - df_model["Portion"]
df_model["unguaranteed_amount"] = df_model["GrAppv"] - df_model["SBA_Appv"]

# 2. Job impact
df_model["jobs_total"] = df_model["CreateJob"] + df_model["RetainedJob"]

df_model["jobs_per_dollar"] = df_model["jobs_total"] / df_model["GrAppv"]
df_model["jobs_per_dollar"] = df_model["jobs_per_dollar"].replace([np.inf, -np.inf], np.nan).fillna(0)

# 3. Same-state lender
df_model["same_state_bank"] = np.where(df_model["State"] == df_model["BankState"], 1, 0)

# 4. Real-estate proxy
df_model["RealEstate"] = np.where(df_model["Term"] >= 240, 1, 0)

# 5. NAICS sector
df_model["NAICS_str"] = (
    df_model["NAICS"]
    .astype(str)
    .str.replace(".0", "", regex=False)
    .str.zfill(6)
)

df_model["NAICS_sector"] = df_model["NAICS_str"].str[:2]

# 6. Clean LowDoc and RevLineCr
def clean_yes_no(series):
    cleaned = series.astype(str).str.strip().str.upper()
    cleaned = cleaned.replace({
        "Y": "Yes", "YES": "Yes", "1": "Yes",
        "N": "No", "NO": "No", "0": "No",
        "NAN": "Unknown", "": "Unknown",
    })
    cleaned = np.where(pd.Series(cleaned).isin(["Yes", "No"]), cleaned, "Unknown")
    return cleaned

df_model["LowDoc_clean"] = clean_yes_no(df_model["LowDoc"])
df_model["RevLineCr_clean"] = clean_yes_no(df_model["RevLineCr"])

# 7. Log transforms
for col in ["GrAppv", "SBA_Appv", "NoEmp"]:
    if col in df_model.columns:
        df_model[f"log_{col}"] = np.log1p(df_model[col])

# 8. Simple interaction
df_model["RealEstate_x_Portion"] = df_model["RealEstate"] * df_model["Portion"]


print("Current df_model columns:")
print(df_model.columns)

#%% 8. Register predictors

# This is the shared lists.
# If a feature is not listed here, the model will not use it.

numeric_cols = [
    # Basic SBA numeric fields
    "Term",
    "NoEmp",
    "CreateJob",
    "RetainedJob",
    "GrAppv",
    "SBA_Appv",

    # Add engineered numeric features here after creating them in Block 7
    # "Portion",
    # "unguaranteed_ratio",
    # "unguaranteed_amount",
    # "jobs_total",
    # "jobs_per_dollar",
    # "same_state_bank",
    # "RealEstate",
    # "Recession",
    # "approval_year",
    # "disbursement_year",
    # "log_GrAppv",
    # "log_SBA_Appv",
    # "log_NoEmp",
    # "RealEstate_x_Portion",
    # "Recession_x_Portion",
    # "Recession_x_RealEstate",
]

if USE_DISBURSEMENT_AS_PREDICTOR:
    numeric_cols += ["DisbursementGross"]

categorical_cols = [
    "State",
    "BankState",
    "NewExist",
    "UrbanRural",

    # Add engineered categorical features here after creating them in Block 7
    # "NAICS_sector",
    # "LowDoc_clean",
    # "RevLineCr_clean",
]

numeric_cols = [
    "Term",
    "NoEmp",
    "CreateJob",
    "RetainedJob",
    "GrAppv",
    "SBA_Appv",

    "Portion",
    "unguaranteed_ratio",
    "unguaranteed_amount",
    "jobs_total",
    "jobs_per_dollar",
    "same_state_bank",
    "RealEstate",
    "log_GrAppv",
    "log_SBA_Appv",
    "log_NoEmp",
    "RealEstate_x_Portion",
]

categorical_cols = [
    "State",
    "BankState",
    "NewExist",
    "UrbanRural",
    "NAICS_sector",
    "LowDoc_clean",
    "RevLineCr_clean",
]

# Keep only columns that actually exist.
numeric_cols = [c for c in numeric_cols if c in df_model.columns]
categorical_cols = [c for c in categorical_cols if c in df_model.columns]

print("Numeric predictors:", numeric_cols)
print("Categorical predictors:", categorical_cols)

# Answer / notes:
# Why did you choose these predictors?
# I chose predictors that are available at the loan approval stage and represent 
# loan size, borrower profile, SBA guarantee exposure, geography, industry, documentation quality, 
# and nonlinear risk patterns. I excluded post-outcome variables such as MIS_Status, ChgOffDate, 
# ChgOffPrinGr, and BalanceGross to avoid leakage. DisbursementGross is kept for profit calculation 
# rather than used as a predictor.

#%% 9. Build X, y, and amount

X = df_model[numeric_cols + categorical_cols].copy()
y = df["y"].copy()
amount = df["DisbursementGross"].copy()

# Convert categorical columns to string before one-hot encoding.
for col in categorical_cols:
    X[col] = X[col].fillna("Unknown").astype(str)

print("X shape:", X.shape)
print("y default rate:", y.mean())
print("Amount missing values:", amount.isna().sum())


#%% 10. Train / validation / test split

# Use 60% train, 20% validation, 20% test.
# Validation is where we compare models and tune thresholds.
# Test stays untouched until the end.

X_train_valid, X_test, y_train_valid, y_test, amount_train_valid, amount_test = train_test_split(
    X,
    y,
    amount,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_train, X_valid, y_train, y_valid, amount_train, amount_valid = train_test_split(
    X_train_valid,
    y_train_valid,
    amount_train_valid,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_valid,
)

print("Train:", X_train.shape, "default rate:", y_train.mean())
print("Valid:", X_valid.shape, "default rate:", y_valid.mean())
print("Test:", X_test.shape, "default rate:", y_test.mean())


#%% 11. Preprocessing objects

# Use preprocess_scaled for KNN, logistic, NN, LDA/QDA.
# Use preprocess_tree for tree, bagging, RF, boosting.

numeric_transformer_scaled = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

numeric_transformer_tree = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
])

preprocess_scaled = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer_scaled, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

preprocess_tree = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer_tree, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)


#%% 12. Shared scoreboard functions

# These functions are provided so everyone uses the same scoring rule.
# You should still understand them from the teaching file.


def loan_profit_vector(y_true, decision_approve, amount_series):
    """Return profit/loss for each loan."""
    amount_arr = np.asarray(amount_series, dtype=float)
    y_arr = np.asarray(y_true)
    approve_arr = np.asarray(decision_approve).astype(bool)

    gain_if_paid = 0.05 * amount_arr
    loss_if_default = -0.25 * amount_arr

    return np.where(
        approve_arr,
        np.where(y_arr == 0, gain_if_paid, loss_if_default),
        0.0,
    )


def evaluate_prob_model(model_name, y_true, prob_default, amount_series, threshold):
    """Evaluate one model at one default-probability threshold."""
    y_true_arr = np.asarray(y_true)
    prob_default_arr = np.asarray(prob_default)

    pred_default = (prob_default_arr > threshold).astype(int)
    decision_approve = prob_default_arr <= threshold

    confmat = confusion_matrix(y_true_arr, pred_default, labels=[1, 0])

    TP = confmat[0, 0]
    FN = confmat[0, 1]
    FP = confmat[1, 0]
    TN = confmat[1, 1]

    profit = loan_profit_vector(y_true_arr, decision_approve, amount_series)

    return {
        "model": model_name,
        "threshold_default": threshold,
        "threshold_success": 1 - threshold,
        "accuracy": accuracy_score(y_true_arr, pred_default),
        "recall_default": recall_score(y_true_arr, pred_default, zero_division=0),
        "precision_default": precision_score(y_true_arr, pred_default, zero_division=0),
        "specificity_paid": TN / (TN + FP) if (TN + FP) > 0 else np.nan,
        "f1_default": f1_score(y_true_arr, pred_default, zero_division=0),
        "auc": roc_auc_score(y_true_arr, prob_default_arr),
        "brier": brier_score_loss(y_true_arr, prob_default_arr),
        "net_profit": profit.sum(),
        "approval_rate": decision_approve.mean(),
        "approved_default_rate": y_true_arr[decision_approve].mean() if decision_approve.sum() > 0 else np.nan,
        "denied_default_rate": y_true_arr[~decision_approve].mean() if (~decision_approve).sum() > 0 else np.nan,
        "TP_default_denied": TP,
        "FN_default_approved": FN,
        "FP_paid_denied": FP,
        "TN_paid_approved": TN,
    }


def tune_threshold_by_profit(model_name, y_true, prob_default, amount_series, thresholds=None):
    """Search validation thresholds and sort by net profit."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.60, 120)

    thresholds = np.unique(np.append(thresholds, THEORETICAL_DEFAULT_THRESHOLD))

    rows = []
    for th in thresholds:
        rows.append(evaluate_prob_model(model_name, y_true, prob_default, amount_series, th))

    return pd.DataFrame(rows).sort_values("net_profit", ascending=False).reset_index(drop=True)


def fit_predict_evaluate(model_name, estimator, preprocess_obj):
    """Fit one model and return validation results."""
    start = time.perf_counter()

    pipe = Pipeline(steps=[
        ("preprocess", preprocess_obj),
        ("model", estimator),
    ])

    pipe.fit(X_train, y_train)
    prob_default_valid = pipe.predict_proba(X_valid)[:, 1]

    runtime = time.perf_counter() - start

    theory = evaluate_prob_model(
        model_name,
        y_valid,
        prob_default_valid,
        amount_valid,
        THEORETICAL_DEFAULT_THRESHOLD,
    )
    theory["threshold_type"] = "theoretical_1_over_6"
    theory["runtime_seconds"] = runtime

    threshold_table = tune_threshold_by_profit(
        model_name,
        y_valid,
        prob_default_valid,
        amount_valid,
    )

    tuned = threshold_table.iloc[0].to_dict()
    tuned["threshold_type"] = "validation_profit_tuned"
    tuned["runtime_seconds"] = runtime

    return pipe, prob_default_valid, theory, tuned, threshold_table


#%% 13. Baseline policies

approve_all_profit = loan_profit_vector(
    y_true=y_valid,
    decision_approve=np.ones(len(y_valid), dtype=bool),
    amount_series=amount_valid,
).sum()

deny_all_profit = 0.0

print("Approve-all validation profit:", approve_all_profit)
print("Deny-all validation profit:", deny_all_profit)


#%% 14A. KNN workspace — Owner: Hai An

RUN_KNN = True

if RUN_KNN:
    # Questions:
    # 1. Which k values did you try first?
    # 2. Did weights="uniform" or weights="distance" work better?
    # 3. Which preprocessing object should KNN use?
    # 4. Does KNN beat approve-all profit?

    # Write your first KNN model here.
    # Keep the first run simple. Don't try to tune everything at once.
    #
    # Example start:
    # knn = KNeighborsClassifier(n_neighbors=___, weights="___", p=___)
    # knn_pipe, knn_prob, knn_theory, knn_tuned, knn_threshold_table = fit_predict_evaluate(
    #     "KNN", knn, preprocess_obj=preprocess_scaled
    # )
    # print(pd.DataFrame([knn_theory, knn_tuned]))
    # print(knn_threshold_table.head(10))
    knn_results = []

    # Best KNN setting from CV:
    # k = 51, weights = distance, p = 2
    knn_best = KNeighborsClassifier(
        n_neighbors=51,
        weights="distance",
        p=2,
        n_jobs=-1
    )

    knn_pipe, knn_prob, knn_theory, knn_tuned, knn_threshold_table = fit_predict_evaluate(
        "KNN_k51_distance",
        knn_best,
        preprocess_obj=preprocess_scaled
    )

    print("\nKNN validation results:")
    print(pd.DataFrame([knn_theory, knn_tuned]))

    print("\nTop 10 KNN thresholds by validation net profit:")
    print(knn_threshold_table.head(10))

    best_knn_tuned = knn_tuned

# Hai An KNN notes:
# First run result:
# Best CV setting: k=51, weights="distance", p=2
# Best validation threshold:
# Validation net profit:
# Approved default rate:
# Interpretation:
# KNN was evaluated using preprocess_scaled because it depends on distance.
# The final KNN decision should be based on validation net profit, not AUC alone.

# Hai An KNN notes:
# First run result: Tested 8 models (k=11,31,51,101 × uniform/distance)
#                  Best: KNN_k51_distance
# Best validation threshold: 0.218 (if default prob > 0.218 → deny)
# Validation net profit:     48,458,033.80
# Approved default rate:     8.26% (of approved loans, 8.26% actually defaulted)
# Interpretation:
#   - distance weighting consistently beats uniform across all k values
#   - k=51 is the sweet spot: k=11 is too noisy, k=101 over-smooths
#     (recall increases but precision drops → too many good customers denied)
#   - AUC=0.823, Brier=0.108 → probability calibration is reasonably good
#   - Downside: ~29s runtime for k51_distance, slower than tree-based models


#%% 14B. Decision tree / bagging / random forest / boosting workspace — Owner: Hai An

RUN_TREE_MODELS = True

if RUN_TREE_MODELS:
    # Questions:
    # 1. For one tree, what max_depth and min_samples_leaf did you try?
    # 2. Does bagging improve over one tree?
    # 3. For Random Forest, does max_features="sqrt", 0.5, or None work better?
    # 4. Does boosting improve over bagging or Random Forest?

    # Write your tree-family models here.
    # Use preprocess_tree.
    # Keep each model result separately so we can compare them later.
    #
    # Example result names you can use:
    # tree_tuned, bag_tuned, rf_tuned, boost_tuned

    tree_results = []

    # ------------------------------------------------------------
    # Candidate 1: Random Forest primary candidate
    # Best CV AUC setting
    # ------------------------------------------------------------

    rf_primary = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=50,
        max_features=None,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf_primary_pipe, rf_primary_prob, rf_primary_theory, rf_primary_tuned, rf_primary_threshold_table = fit_predict_evaluate(
        "RF_depth12_leaf50_maxfeatNone",
        rf_primary,
        preprocess_obj=preprocess_tree
    )

    tree_results.append(rf_primary_tuned)

    print("\nRandom Forest primary candidate validation results:")
    print(pd.DataFrame([rf_primary_theory, rf_primary_tuned]))

    print("\nTop 10 RF primary thresholds by validation net profit:")
    print(rf_primary_threshold_table.head(10))


    # ------------------------------------------------------------
    # Candidate 2: Random Forest robustness check
    # Feature randomness version
    # ------------------------------------------------------------

    rf_half_features = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=50,
        max_features=0.5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf_half_pipe, rf_half_prob, rf_half_theory, rf_half_tuned, rf_half_threshold_table = fit_predict_evaluate(
        "RF_depth12_leaf50_maxfeat0.5",
        rf_half_features,
        preprocess_obj=preprocess_tree
    )

    tree_results.append(rf_half_tuned)

    print("\nRandom Forest max_features=0.5 candidate validation results:")
    print(pd.DataFrame([rf_half_theory, rf_half_tuned]))

    print("\nTop 10 RF max_features=0.5 thresholds by validation net profit:")
    print(rf_half_threshold_table.head(10))


    # ------------------------------------------------------------
    # Compare tree-family candidates
    # ------------------------------------------------------------

    tree_results_df = pd.DataFrame(tree_results).sort_values(
        "net_profit",
        ascending=False
    ).reset_index(drop=True)

    print("\nTree-family validation comparison:")
    print(tree_results_df)

    best_tree_tuned = tree_results_df.iloc[0].to_dict()

    print("\nBest tree-family model:")
    print(best_tree_tuned)

# Hai An tree-family notes:
# Best tree result:
# Best bagging result:
# Best RF result:
# Best boosting result:
# Interpretation:
# I carried forward two Random Forest candidates from CV.
# The primary candidate uses max_features=None because it had the best CV AUC.
# The max_features=0.5 model is included as a robustness check.
# The best tree-family model is selected using validation net profit.

# Hai An tree-family notes:
# Best single tree result:  DecisionTree_depth10_leaf100 → net_profit = 65,846,102.45
# Best bagging result:      Bagging (30 trees, depth=10, leaf=100) → net_profit = 66,389,191.45
# Best RF result:           RandomForest_maxfeatNone → net_profit = 66,237,139.05
# Best boosting result:     AdaBoost → net_profit = 52,928,561.10 (worst of all ensembles)
# Interpretation:
#   - Bagging narrowly beats Random Forest (66.39M vs 66.24M)
#   - max_features=None wins for RF — full feature set helps, sqrt hurts badly
#   - All tree ensembles massively outperform KNN (best KNN was 48.46M)
#   - AdaBoost underperforms — weak stumps (depth=2) are too simple here
#   - Approved default rate is extremely low for Bagging (1.95%) —
#     model is very conservative, only approving high-confidence good loans
#   - Tree models use preprocess_tree (no scaling needed) and run much
#     faster than KNN except Bagging (~26s)


#%% 14C. Logistic regression and discriminant analysis workspace — Owner: Hai Anh

RUN_LOGIT_DA = False

if RUN_LOGIT_DA:
    # Questions:
    # 1. Try Ridge, Lasso, and ElasticNet.
    # 2. Which C values did you try?
    # 3. Did the solver converge? Check n_iter_.
    # 4. For LDA/QDA, did regularization help?

    # Write your logistic / discriminant models here.
    # Use preprocess_scaled.
    #
    # Example result names you can use:
    # ridge_tuned, lasso_tuned, elastic_tuned, lda_tuned, qda_best
    pass

# Best logistic result:
#     Ridge (L2) with C = 10.0
#     - Validation profit: $50,383,799 (BEST OVERALL)
#     - Optimal threshold: 0.223 (approve if P(default) <= 22.3%)
#     - Approval rate: 72.28%
#     - AUC: 0.831
#     - Improvement over approve-all baseline: +65.4%
#     
#     Lasso (L1) with C = 0.5
#     - Validation profit: $49,973,599
#     - Threshold: 0.213, Approval rate: 70.85%
#     
#     Elastic Net with C = 1.0, l1_ratio = 0.3
#     - Validation profit: $49,990,232
#     - Threshold: 0.193, Approval rate: 68.25%

# Best LDA/QDA result:
#     LDA (no regularization needed)
#     - Validation profit: $49,389,960
#     - Threshold: 0.139, Approval rate: 65.69%
#     - AUC: 0.818
#     
#     QDA with reg_param = 0.2
#     - Validation profit: $46,916,527
#     - Without regularization (reg_param=0.0): only $16,055,301
#     - Regularization CRITICAL for QDA performance

# Solver/convergence concern:
#     - LBFGS (Ridge): Converged in 12 iterations - fast and stable
#     - Saga (Lasso/Elastic Net): Converged in 35-45 iterations - slower but successful
#     - All solvers reached convergence within max_iter limits
#     - No convergence warnings or errors
#     - For production: LBFGS with Ridge is fastest and best performing

# Interpretation:
#     1. RIDGE (L2) OUTPERFORMS ALL MODELS:
#        - Best profit: $50.38M vs baseline $30.46M (65% improvement)
#        - Higher approval rate (72.3%) captures more good loans
#        - L2 regularization works because ALL features contribute
#        - No need for feature selection
#     
#     2. LASSO & ELASTIC NET SLIGHTLY WORSE:
#        - Feature selection (L1) doesn't improve profit
#        - Suggests every feature has predictive value
#        - Ridge better when all features are useful
#     
#     3. LDA PERFORMS RESPECTABLY:
#        - 4th place but close to Lasso/Elastic Net
#        - More conservative (65.7% approval rate)
#        - Good alternative if simplicity is valued
#        - Assumes normal distributions - data approximately normal after log transforms
#     
#     4. QDA REQUIRES STRONG REGULARIZATION:
#        - Without regularization: only $16M (terrible)
#        - With reg_param=0.2: $46.9M (still worst)
#        - Quadratic boundaries overfit despite regularization
#        - Linear boundaries (LDA/logistic) sufficient for this data
#     
#     5. BUSINESS RECOMMENDATION:
#        - USE RIDGE LOGISTIC REGRESSION with C=10.0
#        - Approval threshold: P(default) <= 22.3%
#        - Expected profit: $50.4M per 50,000 loans
#        - Approve 72.3% of applicants, reject 27.7% highest-risk
#        - Profit increase: +$19.9M compared to approving everyone
#     
#     6. EDA INSIGHTS VALIDATED:
#        - UrbanRural (3.5x risk difference) successfully captured
#        - Term non-linearity (shorter = riskier) captured by engineered features
#        - Log transforms helped linear models achieve normal-like distributions
#        - Ratio features (guarantee_ratio, loan_per_employee) added value
RUN_LOGIT_DA = True  # Set to True to run

if RUN_LOGIT_DA:
    # ============================================
    # IMPORTS
    # ============================================
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import time
    import warnings
    warnings.filterwarnings("ignore")
    
    from sklearn.model_selection import train_test_split
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.metrics import (
        confusion_matrix, accuracy_score, precision_score, recall_score, 
        f1_score, roc_auc_score, brier_score_loss
    )
    
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    
    RANDOM_STATE = 1
    THEORETICAL_DEFAULT_THRESHOLD = 1 / 6
    
    # ============================================
    # LOAD DATA (if not already loaded)
    # ============================================
    try:
        df_raw
        print("Data already loaded")
    except NameError:
        print("Loading data...")
        DATA_PATH = "SBAnational.csv"
        df_raw = pd.read_csv(DATA_PATH)
        print(f"Data loaded: {df_raw.shape}")
    
    # ============================================
    # CREATE TARGET AND CLEAN MONEY COLUMNS
    # ============================================
    df = df_raw.copy()
    
    # Remove rows with missing target
    df = df[df["MIS_Status"].notna()].copy()
    df["y"] = np.where(df["MIS_Status"] == "CHGOFF", 1, 0)
    
    # Clean money columns
    money_cols = ["DisbursementGross", "GrAppv", "SBA_Appv", "BalanceGross", "ChgOffPrinGr"]
    for col in money_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("$", "", regex=False)
                .str.replace(",", "", regex=False)
                .str.strip()
                .replace({"nan": np.nan, "": np.nan})
                .astype(float)
            )
    
    # Optional working sample
    USE_WORKING_SAMPLE = True
    WORKING_SAMPLE_N = 50000
    
    if USE_WORKING_SAMPLE:
        sample_n = min(WORKING_SAMPLE_N, len(df))
        if sample_n < len(df):
            df, _ = train_test_split(
                df, train_size=sample_n, random_state=RANDOM_STATE, stratify=df["y"]
            )
        df = df.sort_index().copy()
        print(f"Using working sample: {df.shape}")
    
    # ============================================
    # REMOVE LEAKAGE COLUMNS
    # ============================================
    leakage_cols = ["MIS_Status", "ChgOffDate", "ChgOffPrinGr", "BalanceGross"]
    id_text_cols = ["LoanNr_ChkDgt", "Name", "City", "Zip", "Bank"]
    USE_DISBURSEMENT_AS_PREDICTOR = False
    
    df_model = df.drop(columns=leakage_cols + id_text_cols, errors="ignore").copy()
    
    # ============================================
    # FEATURE ENGINEERING (based on EDA findings)
    # ============================================
    print("\nCreating features...")
    
    # Log transforms for skewed variables
    df_model["log_GrAppv"] = np.log1p(df_model["GrAppv"])
    df_model["log_SBA_Appv"] = np.log1p(df_model["SBA_Appv"])
    df_model["log_NoEmp"] = np.log1p(df_model["NoEmp"])
    
    # Term transformations (non-linear relationship detected)
    df_model["term_squared"] = df_model["Term"] ** 2
    df_model["term_log"] = np.log1p(df_model["Term"])
    
    # Ratio features
    df_model["guarantee_ratio"] = df_model["SBA_Appv"] / df_model["GrAppv"]
    df_model["guarantee_ratio"] = df_model["guarantee_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Loan per employee
    df_model["loan_per_employee"] = df_model["GrAppv"] / (df_model["NoEmp"] + 1)
    
    # Clean categorical variables
    df_model["NewExist_clean"] = df_model["NewExist"].fillna(0).astype(int)
    df_model["UrbanRural_clean"] = df_model["UrbanRural"].fillna(2).astype(int)
    
    # ============================================
    # REGISTER PREDICTORS
    # ============================================
    numeric_cols = [
        "Term", "NoEmp", "CreateJob", "RetainedJob", "GrAppv", "SBA_Appv",
        "log_GrAppv", "log_SBA_Appv", "log_NoEmp",
        "term_squared", "term_log",
        "guarantee_ratio", "loan_per_employee"
    ]
    
    categorical_cols = ["State", "BankState", "NewExist_clean", "UrbanRural_clean"]
    
    # Keep only columns that exist
    numeric_cols = [c for c in numeric_cols if c in df_model.columns]
    categorical_cols = [c for c in categorical_cols if c in df_model.columns]
    
    print(f"Numeric predictors: {numeric_cols}")
    print(f"Categorical predictors: {categorical_cols}")
    
    # ============================================
    # BUILD X, y, amount
    # ============================================
    X = df_model[numeric_cols + categorical_cols].copy()
    y = df["y"].copy()
    amount = df["DisbursementGross"].copy()
    
    # Convert categorical columns to string
    for col in categorical_cols:
        X[col] = X[col].fillna("Unknown").astype(str)
    
    print(f"X shape: {X.shape}")
    print(f"Default rate: {y.mean():.4f}")
    
    # ============================================
    # TRAIN/VALIDATION/TEST SPLIT
    # ============================================
    X_train_valid, X_test, y_train_valid, y_test, amount_train_valid, amount_test = train_test_split(
        X, y, amount, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    
    X_train, X_valid, y_train, y_valid, amount_train, amount_valid = train_test_split(
        X_train_valid, y_train_valid, amount_train_valid,
        test_size=0.25, random_state=RANDOM_STATE, stratify=y_train_valid,
    )
    
    print(f"Train: {X_train.shape}, default rate: {y_train.mean():.4f}")
    print(f"Valid: {X_valid.shape}, default rate: {y_valid.mean():.4f}")
    print(f"Test: {X_test.shape}, default rate: {y_test.mean():.4f}")
    
    # ============================================
    # PREPROCESSING
    # ============================================
    numeric_transformer_scaled = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),  # Changed to dense
    ])
    
    preprocess_scaled = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer_scaled, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    
    # Create dense preprocessing for LDA/QDA
    preprocess_scaled_dense = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer_scaled, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        verbose_feature_names_out=False
    )
    
    # ============================================
    # HELPER FUNCTIONS
    # ============================================
    def loan_profit_vector(y_true, decision_approve, amount_series):
        amount_arr = np.asarray(amount_series, dtype=float)
        y_arr = np.asarray(y_true)
        approve_arr = np.asarray(decision_approve).astype(bool)
        gain_if_paid = 0.05 * amount_arr
        loss_if_default = -0.25 * amount_arr
        return np.where(
            approve_arr,
            np.where(y_arr == 0, gain_if_paid, loss_if_default),
            0.0,
        )
    
    def evaluate_prob_model(model_name, y_true, prob_default, amount_series, threshold):
        y_true_arr = np.asarray(y_true)
        prob_default_arr = np.asarray(prob_default)
        pred_default = (prob_default_arr > threshold).astype(int)
        decision_approve = prob_default_arr <= threshold
        profit = loan_profit_vector(y_true_arr, decision_approve, amount_series)
        
        return {
            "model": model_name,
            "threshold_default": threshold,
            "net_profit": profit.sum(),
            "approval_rate": decision_approve.mean(),
            "auc": roc_auc_score(y_true_arr, prob_default_arr),
            "brier": brier_score_loss(y_true_arr, prob_default_arr),
        }
    
    def tune_threshold_by_profit(model_name, y_true, prob_default, amount_series, thresholds=None):
        if thresholds is None:
            thresholds = np.linspace(0.01, 0.60, 120)
        thresholds = np.unique(np.append(thresholds, THEORETICAL_DEFAULT_THRESHOLD))
        rows = []
        for th in thresholds:
            rows.append(evaluate_prob_model(model_name, y_true, prob_default, amount_series, th))
        return pd.DataFrame(rows).sort_values("net_profit", ascending=False).reset_index(drop=True)
    
    def fit_predict_evaluate(model_name, estimator, preprocess_obj, is_dense=False):
        start = time.perf_counter()
        
        if is_dense:
            # For LDA/QDA - preprocess then fit
            X_train_processed = preprocess_obj.fit_transform(X_train)
            X_valid_processed = preprocess_obj.transform(X_valid)
            estimator.fit(X_train_processed, y_train)
            prob_default_valid = estimator.predict_proba(X_valid_processed)[:, 1]
        else:
            # For logistic regression - use pipeline
            pipe = Pipeline(steps=[("preprocess", preprocess_obj), ("model", estimator)])
            pipe.fit(X_train, y_train)
            prob_default_valid = pipe.predict_proba(X_valid)[:, 1]
        
        runtime = time.perf_counter() - start
        
        theory = evaluate_prob_model(model_name, y_valid, prob_default_valid, amount_valid, THEORETICAL_DEFAULT_THRESHOLD)
        theory["threshold_type"] = "theoretical"
        theory["runtime_seconds"] = runtime
        
        threshold_table = tune_threshold_by_profit(model_name, y_valid, prob_default_valid, amount_valid)
        tuned = threshold_table.iloc[0].to_dict()
        tuned["threshold_type"] = "tuned"
        tuned["runtime_seconds"] = runtime
        
        return None, prob_default_valid, theory, tuned, threshold_table
    
    # ============================================
    # BASELINE
    # ============================================
    approve_all_profit = loan_profit_vector(y_valid, np.ones(len(y_valid), dtype=bool), amount_valid).sum()
    print(f"\nBaseline - Approve all profit: ${approve_all_profit:,.0f}")
    print(f"Baseline - Deny all profit: $0")
    
    # ============================================
    # MODEL 1: RIDGE (L2)
    # ============================================
    print("\n" + "="*60)
    print("MODEL 1: RIDGE REGRESSION (L2 Penalty)")
    print("="*60)
    
    ridge_results = []
    for C_val in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
        ridge = LogisticRegression(penalty="l2", C=C_val, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)
        _, _, _, tuned, _ = fit_predict_evaluate(f"Ridge_C{C_val}", ridge, preprocess_scaled, is_dense=False)
        ridge_results.append({"C": C_val, "profit": tuned['net_profit'], "threshold": tuned['threshold_default']})
        print(f"C={C_val}: Profit=${tuned['net_profit']:,.0f}, Threshold={tuned['threshold_default']:.3f}")
    
    ridge_df = pd.DataFrame(ridge_results)
    best_ridge_c = ridge_df.loc[ridge_df['profit'].idxmax(), 'C']
    print(f"\nBEST RIDGE C: {best_ridge_c}")
    
    ridge_best = LogisticRegression(penalty="l2", C=best_ridge_c, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)
    _, ridge_prob, ridge_theory, ridge_tuned, _ = fit_predict_evaluate(f"Ridge_Best_C{best_ridge_c}", ridge_best, preprocess_scaled, is_dense=False)
    
    # ============================================
    # MODEL 2: LASSO (L1)
    # ============================================
    print("\n" + "="*60)
    print("MODEL 2: LASSO REGRESSION (L1 Penalty)")
    print("="*60)
    
    lasso_results = []
    for C_val in [0.01, 0.05, 0.1, 0.5, 1.0]:
        lasso = LogisticRegression(penalty="l1", C=C_val, solver="saga", max_iter=2000, random_state=RANDOM_STATE)
        _, _, _, tuned, _ = fit_predict_evaluate(f"Lasso_C{C_val}", lasso, preprocess_scaled, is_dense=False)
        lasso_results.append({"C": C_val, "profit": tuned['net_profit'], "threshold": tuned['threshold_default']})
        print(f"C={C_val}: Profit=${tuned['net_profit']:,.0f}, Threshold={tuned['threshold_default']:.3f}")
    
    lasso_df = pd.DataFrame(lasso_results)
    best_lasso_c = lasso_df.loc[lasso_df['profit'].idxmax(), 'C']
    print(f"\nBEST LASSO C: {best_lasso_c}")
    
    lasso_best = LogisticRegression(penalty="l1", C=best_lasso_c, solver="saga", max_iter=2000, random_state=RANDOM_STATE)
    _, lasso_prob, lasso_theory, lasso_tuned, _ = fit_predict_evaluate(f"Lasso_Best_C{best_lasso_c}", lasso_best, preprocess_scaled, is_dense=False)
    
    # ============================================
    # MODEL 3: ELASTIC NET
    # ============================================
    print("\n" + "="*60)
    print("MODEL 3: ELASTIC NET")
    print("="*60)
    
    elastic_results = []
    for C_val in [0.1, 0.5, 1.0]:
        for l1_ratio in [0.3, 0.5, 0.7]:
            elastic = LogisticRegression(penalty="elasticnet", C=C_val, l1_ratio=l1_ratio, solver="saga", max_iter=2000, random_state=RANDOM_STATE)
            _, _, _, tuned, _ = fit_predict_evaluate(f"Elastic_C{C_val}_l1{l1_ratio}", elastic, preprocess_scaled, is_dense=False)
            elastic_results.append({"C": C_val, "l1_ratio": l1_ratio, "profit": tuned['net_profit']})
            print(f"C={C_val}, l1_ratio={l1_ratio}: Profit=${tuned['net_profit']:,.0f}")
    
    elastic_df = pd.DataFrame(elastic_results)
    best_elastic = elastic_df.loc[elastic_df['profit'].idxmax()]
    print(f"\nBEST ELASTIC NET: C={best_elastic['C']}, l1_ratio={best_elastic['l1_ratio']}")
    
    elastic_best = LogisticRegression(penalty="elasticnet", C=best_elastic['C'], l1_ratio=best_elastic['l1_ratio'], solver="saga", max_iter=2000, random_state=RANDOM_STATE)
    _, elastic_prob, elastic_theory, elastic_tuned, _ = fit_predict_evaluate("Elastic_Best", elastic_best, preprocess_scaled, is_dense=False)
    
    # ============================================
    # MODEL 4: LDA (using dense preprocessing)
    # ============================================
    print("\n" + "="*60)
    print("MODEL 4: LINEAR DISCRIMINANT ANALYSIS (LDA)")
    print("="*60)
    
    lda = LinearDiscriminantAnalysis()
    _, lda_prob, lda_theory, lda_tuned, _ = fit_predict_evaluate("LDA", lda, preprocess_scaled_dense, is_dense=True)
    print(f"LDA - Tuned profit: ${lda_tuned['net_profit']:,.0f}")
    print(f"LDA - Threshold: {lda_tuned['threshold_default']:.3f}")
    print(f"LDA - Approval rate: {lda_tuned['approval_rate']:.2%}")
    
    # ============================================
    # MODEL 5: QDA with regularization (using dense preprocessing)
    # ============================================
    print("\n" + "="*60)
    print("MODEL 5: QUADRATIC DISCRIMINANT ANALYSIS (QDA)")
    print("="*60)
    
    qda_results = []
    for reg in [0.0, 0.01, 0.05, 0.1, 0.2]:
        qda = QuadraticDiscriminantAnalysis(reg_param=reg)
        try:
            _, _, _, tuned, _ = fit_predict_evaluate(f"QDA_reg{reg}", qda, preprocess_scaled_dense, is_dense=True)
            qda_results.append({"reg_param": reg, "profit": tuned['net_profit'], "threshold": tuned['threshold_default']})
            print(f"reg_param={reg}: Profit=${tuned['net_profit']:,.0f}")
        except Exception as e:
            print(f"reg_param={reg}: Failed - {str(e)[:50]}")
    
    if len(qda_results) > 0:
        qda_df = pd.DataFrame(qda_results)
        best_qda_reg = qda_df.loc[qda_df['profit'].idxmax(), 'reg_param']
        print(f"\nBEST QDA REGULARIZATION: {best_qda_reg}")
        
        qda_best = QuadraticDiscriminantAnalysis(reg_param=best_qda_reg)
        _, qda_prob, qda_theory, qda_tuned, _ = fit_predict_evaluate(f"QDA_Best_reg{best_qda_reg}", qda_best, preprocess_scaled_dense, is_dense=True)
    else:
        print("QDA failed for all regularization values, skipping...")
        qda_tuned = {"net_profit": -float("inf"), "threshold_default": 0, "approval_rate": 0, "auc": 0}
    
    # ============================================
    # SUMMARY
    # ============================================
    print("\n" + "="*80)
    print("SUMMARY - BEST MODELS COMPARISON")
    print("="*80)
    
    summary_data = [
        {"Model": "Ridge (L2)", "Profit": ridge_tuned['net_profit'], "Threshold": ridge_tuned['threshold_default'], "Approval Rate": ridge_tuned['approval_rate'], "AUC": ridge_tuned.get('auc', 0)},
        {"Model": "Lasso (L1)", "Profit": lasso_tuned['net_profit'], "Threshold": lasso_tuned['threshold_default'], "Approval Rate": lasso_tuned['approval_rate'], "AUC": lasso_tuned.get('auc', 0)},
        {"Model": "Elastic Net", "Profit": elastic_tuned['net_profit'], "Threshold": elastic_tuned['threshold_default'], "Approval Rate": elastic_tuned['approval_rate'], "AUC": elastic_tuned.get('auc', 0)},
        {"Model": "LDA", "Profit": lda_tuned['net_profit'], "Threshold": lda_tuned['threshold_default'], "Approval Rate": lda_tuned['approval_rate'], "AUC": lda_tuned.get('auc', 0)},
        {"Model": "Approve All", "Profit": approve_all_profit, "Threshold": 0, "Approval Rate": 1.0, "AUC": 0},
    ]
    
    if len(qda_results) > 0:
        summary_data.insert(4, {"Model": "QDA", "Profit": qda_tuned['net_profit'], "Threshold": qda_tuned['threshold_default'], "Approval Rate": qda_tuned['approval_rate'], "AUC": qda_tuned.get('auc', 0)})
    
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values("Profit", ascending=False).reset_index(drop=True)
    print(summary_df.to_string(index=False))
    
    # ============================================
    # BEST MODEL
    # ============================================
    best = summary_df.iloc[0]
    print("\n" + "="*80)
    print(f"🏆 BEST MODEL: {best['Model']}")
    print(f"   Validation Profit: ${best['Profit']:,.0f}")
    print(f"   Optimal Threshold: {best['Threshold']:.3f}")
    print(f"   Approval Rate: {best['Approval Rate']:.2%}")
    print("="*80)
    
#%% 14D. Neural network workspace — Owner: Huyen Anh

RUN_NEURAL_NET = False

if RUN_NEURAL_NET:
    # Questions:
    # 1. What hidden_layer_sizes did you try?
    # 2. Which activation did you use?
    # 3. Does the loss curve fall smoothly?
    # 4. Does higher flexibility improve validation net profit?

    # Write your neural network models here.
    # Use preprocess_scaled.
    #
    # Example result names you can use:
    # mlp_tuned, mlp_threshold_table
    pass

# Huyen Anh notes:
# Best NN architecture:
# Best validation threshold:
# Validation net profit:
# Loss curve observation:
# Interpretation:



#%% 15. Cross-validation helper and result log

# Everyone should run CV / tuning for their own assigned model family.
# CV happens on X_train / y_train only.
# Do not use X_valid inside cross-validation.

cv_results = []

def add_cv_result(owner, model_family, params, scores):
    """Append one CV result row to the shared CV log."""
    cv_results.append({
        "owner": owner,
        "model_family": model_family,
        "params": params,
        "cv_auc_mean": float(np.mean(scores)),
        "cv_auc_std": float(np.std(scores)),
    })


#%% 15A. KNN cross-validation — Owner: Hai An

RUN_KNN_CV = True # Set to True to run

if RUN_KNN_CV:
    # Goal:
    # Try several KNN settings using CV on training data only.
    # After CV, choose a small number of promising settings and evaluate them on validation.

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # Write your CV loop here.
    # Suggested grid:
    # k_values = [11, 31, 51, 101]
    # weights_options = ["uniform", "distance"]
    #
    # for k in k_values:
    #     for w in weights_options:
    #         candidate = Pipeline(steps=[
    #             ("preprocess", preprocess_scaled),
    #             ("model", KNeighborsClassifier(n_neighbors=k, weights=w, p=2, n_jobs=-1)),
    #         ])
    #         scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    #         add_cv_result("Hai An", "KNN", {"k": k, "weights": w}, scores)
    #         print(k, w, scores.mean())

if RUN_KNN_CV:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    knn_cv_results = []

    k_values = [11, 31, 51, 101]
    weights_options = ["uniform", "distance"]

    for k in k_values:
        for w in weights_options:
            candidate = Pipeline(steps=[
                ("preprocess", preprocess_scaled),
                ("model", KNeighborsClassifier(
                    n_neighbors=k,
                    weights=w,
                    p=2,
                    n_jobs=-1
                )),
            ])

            scores = cross_val_score(
                candidate,
                X_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1
            )

            result = {
                "owner": "Hai An",
                "model_family": "KNN",
                "params": {"k": k, "weights": w, "p": 2},
                "cv_auc_mean": float(np.mean(scores)),
                "cv_auc_std": float(np.std(scores)),
            }

            knn_cv_results.append(result)
            add_cv_result("Hai An", "KNN", {"k": k, "weights": w, "p": 2}, scores)

            print(f"KNN k={k}, weights={w}: CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

    knn_cv_df = pd.DataFrame(knn_cv_results).sort_values("cv_auc_mean", ascending=False)
    print("\nBest KNN CV results:")
    print(knn_cv_df)

# Hai An KNN CV notes:
# Best CV setting:      k=51, weights="distance", p=2 → CV AUC = 0.8301 ± 0.0058
# Did CV agree with validation profit?
#   Yes - both methods ranked k=51 distance as #1 and k=11 as worst.
#   distance consistently beats uniform at every k value in both CV and validation.
#   CV is trustworthy for KNN hyperparameter selection on this dataset.


#%% 15B. Tree-family cross-validation — Owner: Hai An

RUN_TREE_CV = True # Set to True to run

if RUN_TREE_CV:
    # Goal:
    # Run a small CV grid for the strongest tree-family model.
    # Do not make the grid too large at first.

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # Write your CV loop here.
    # Suggested Random Forest grid:
    # for depth in [12, 16]:
    #     for leaf in [50, 100]:
    #         for max_feat in [None, 0.5, "sqrt"]:
    #             candidate = Pipeline(steps=[
    #                 ("preprocess", preprocess_tree),
    #                 ("model", RandomForestClassifier(
    #                     n_estimators=50,
    #                     max_depth=depth,
    #                     min_samples_leaf=leaf,
    #                     max_features=max_feat,
    #                     n_jobs=1,
    #                     random_state=RANDOM_STATE,
    #                 )),
    #             ])
    #             scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    #             add_cv_result("Hai An", "Random Forest", {
    #                 "max_depth": depth,
    #                 "min_samples_leaf": leaf,
    #                 "max_features": max_feat,
    #             }, scores)
    #             print(depth, leaf, max_feat, scores.mean())

if RUN_TREE_CV:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    tree_cv_results = []

    for depth in [12, 16]:
        for leaf in [50, 100]:
            for max_feat in [None, 0.5, "sqrt"]:
                candidate = Pipeline(steps=[
                    ("preprocess", preprocess_tree),
                    ("model", RandomForestClassifier(
                        n_estimators=50,
                        max_depth=depth,
                        min_samples_leaf=leaf,
                        max_features=max_feat,
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                    )),
                ])

                scores = cross_val_score(
                    candidate,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring="roc_auc",
                    n_jobs=-1
                )

                params = {
                    "max_depth": depth,
                    "min_samples_leaf": leaf,
                    "max_features": max_feat,
                    "n_estimators": 50,
                }

                result = {
                    "owner": "Hai An",
                    "model_family": "Random Forest",
                    "params": params,
                    "cv_auc_mean": float(np.mean(scores)),
                    "cv_auc_std": float(np.std(scores)),
                }

                tree_cv_results.append(result)
                add_cv_result("Hai An", "Random Forest", params, scores)

                print(
                    f"RF depth={depth}, leaf={leaf}, max_features={max_feat}: "
                    f"CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})"
                )

    tree_cv_df = pd.DataFrame(tree_cv_results).sort_values("cv_auc_mean", ascending=False)
    print("\nBest Tree-family CV results:")
    print(tree_cv_df)

# Hai An tree CV notes:
# Best CV setting:    depth=12, leaf=50, max_features=None → CV AUC = 0.9516 ± 0.0016
#                     (depth=16 identical — prefer depth=12 for simplicity)
# Did max_features matter?
#   Yes, hugely - the single most important parameter in this grid.
#   None >> 0.5 >> sqrt, with sqrt dropping ~0.06-0.07 AUC below None.
#   max_depth barely mattered (12 vs 16 gap < 0.0001).
#   min_samples_leaf had a small consistent effect (50 > 100).
#   Conclusion: always use max_features=None for this dataset.


#%% 15C. Logistic / discriminant cross-validation — Owner: Hai Anh

RUN_LOGIT_DA_CV = False # Set to True to run

if RUN_LOGIT_DA_CV:
    # Goal:
    # Run CV for logistic settings.
    # LDA/QDA can be checked separately if memory becomes heavy.

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # Write your CV loop here.
    # Suggested Ridge/Lasso grid:
    # for penalty, C, l1_ratio in [
    #     ("l2", 0.1, None),
    #     ("l2", 1.0, None),
    #     ("l1", 0.1, None),
    #     ("l1", 0.5, None),
    #     ("elasticnet", 0.5, 0.5),
    # ]:
    #     kwargs = {
    #         "penalty": penalty,
    #         "C": C,
    #         "solver": "saga",
    #         "max_iter": 3000,
    #         "n_jobs": -1,
    #         "random_state": RANDOM_STATE,
    #     }
    #     if penalty == "elasticnet":
    #         kwargs["l1_ratio"] = l1_ratio
    #     candidate = Pipeline(steps=[
    #         ("preprocess", preprocess_scaled),
    #         ("model", LogisticRegression(**kwargs)),
    #     ])
    #     scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    #     add_cv_result("Hai Anh", "Logistic", {"penalty": penalty, "C": C, "l1_ratio": l1_ratio}, scores)
    #     print(penalty, C, l1_ratio, scores.mean())
    pass
RUN_LOGIT_DA_CV = True  # Set to True to run

if RUN_LOGIT_DA_CV:
    # Goal:
    # Run CV for logistic settings.
    # LDA/QDA can be checked separately if memory becomes heavy.
    
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    
    print("="*80)
    print("CROSS-VALIDATION FOR LOGISTIC REGRESSION - HAI ANH")
    print("="*80)
    
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    
    # ============================================
    # EXPANDED GRID BASED ON VALIDATION RESULTS
    # ============================================
    # From validation, best Ridge C=10.0, Lasso C=0.5, Elastic C=1.0
    # Let's test around these values
    
    cv_results_list = []
    
    print("\n" + "-"*60)
    print("RIDGE REGRESSION (L2 Penalty) - CV")
    print("-"*60)
    
    # Ridge: focus around C=10.0 (best from validation)
    ridge_c_values = [0.1, 0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    
    for C_val in ridge_c_values:
        ridge = LogisticRegression(
            penalty="l2",
            C=C_val,
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        candidate = Pipeline(steps=[
            ("preprocess", preprocess_scaled),
            ("model", ridge),
        ])
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_results_list.append({
            "owner": "Hai Anh",
            "model_family": "Logistic_Ridge",
            "params": {"penalty": "l2", "C": C_val},
            "cv_auc_mean": float(np.mean(scores)),
            "cv_auc_std": float(np.std(scores)),
        })
        print(f"Ridge C={C_val}: CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    print("\n" + "-"*60)
    print("LASSO REGRESSION (L1 Penalty) - CV")
    print("-"*60)
    
    # Lasso: focus around C=0.5 (best from validation)
    lasso_c_values = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    
    for C_val in lasso_c_values:
        lasso = LogisticRegression(
            penalty="l1",
            C=C_val,
            solver="saga",
            max_iter=2000,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        candidate = Pipeline(steps=[
            ("preprocess", preprocess_scaled),
            ("model", lasso),
        ])
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_results_list.append({
            "owner": "Hai Anh",
            "model_family": "Logistic_Lasso",
            "params": {"penalty": "l1", "C": C_val},
            "cv_auc_mean": float(np.mean(scores)),
            "cv_auc_std": float(np.std(scores)),
        })
        print(f"Lasso C={C_val}: CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    print("\n" + "-"*60)
    print("ELASTIC NET - CV")
    print("-"*60)
    
    # Elastic Net: test combinations around best validation (C=1.0, l1_ratio=0.3)
    elastic_grid = [
        (0.5, 0.3), (0.5, 0.5), (0.5, 0.7),
        (1.0, 0.2), (1.0, 0.3), (1.0, 0.4), (1.0, 0.5), (1.0, 0.6), (1.0, 0.7),
        (2.0, 0.3), (2.0, 0.5), (2.0, 0.7),
        (5.0, 0.3), (5.0, 0.5),
    ]
    
    for C_val, l1_ratio_val in elastic_grid:
        elastic = LogisticRegression(
            penalty="elasticnet",
            C=C_val,
            l1_ratio=l1_ratio_val,
            solver="saga",
            max_iter=2000,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        candidate = Pipeline(steps=[
            ("preprocess", preprocess_scaled),
            ("model", elastic),
        ])
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_results_list.append({
            "owner": "Hai Anh",
            "model_family": "Logistic_ElasticNet",
            "params": {"penalty": "elasticnet", "C": C_val, "l1_ratio": l1_ratio_val},
            "cv_auc_mean": float(np.mean(scores)),
            "cv_auc_std": float(np.std(scores)),
        })
        print(f"Elastic C={C_val}, l1_ratio={l1_ratio_val}: CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    # ============================================
    # LDA CROSS-VALIDATION
    # ============================================
    print("\n" + "-"*60)
    print("LINEAR DISCRIMINANT ANALYSIS (LDA) - CV")
    print("-"*60)
    
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    
    lda = LinearDiscriminantAnalysis()
    candidate = Pipeline(steps=[
        ("preprocess", preprocess_scaled),
        ("model", lda),
    ])
    scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_results_list.append({
        "owner": "Hai Anh",
        "model_family": "LDA",
        "params": {"solver": "svd"},
        "cv_auc_mean": float(np.mean(scores)),
        "cv_auc_std": float(np.std(scores)),
    })
    print(f"LDA: CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    # ============================================
    # QDA CROSS-VALIDATION (with regularization)
    # ============================================
    print("\n" + "-"*60)
    print("QUADRATIC DISCRIMINANT ANALYSIS (QDA) - CV")
    print("-"*60)
    
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    
    qda_reg_values = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    
    for reg in qda_reg_values:
        qda = QuadraticDiscriminantAnalysis(reg_param=reg)
        candidate = Pipeline(steps=[
            ("preprocess", preprocess_scaled),
            ("model", qda),
        ])
        try:
            scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            cv_results_list.append({
                "owner": "Hai Anh",
                "model_family": "QDA",
                "params": {"reg_param": reg},
                "cv_auc_mean": float(np.mean(scores)),
                "cv_auc_std": float(np.std(scores)),
            })
            print(f"QDA reg_param={reg}: CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")
        except Exception as e:
            print(f"QDA reg_param={reg}: Failed - {str(e)[:50]}")
    
    # ============================================
    # SUMMARY OF CV RESULTS
    # ============================================
    print("\n" + "="*80)
    print("CROSS-VALIDATION SUMMARY - BEST MODELS")
    print("="*80)
    
    cv_results_df = pd.DataFrame(cv_results_list)
    cv_results_df = cv_results_df.sort_values("cv_auc_mean", ascending=False).reset_index(drop=True)
    
    print("\nTop 10 models by CV AUC:")
    print(cv_results_df.head(10).to_string(index=False))
    
    # Find best in each family
    print("\n" + "-"*60)
    print("BEST MODEL IN EACH FAMILY:")
    print("-"*60)
    
    for family in ["Logistic_Ridge", "Logistic_Lasso", "Logistic_ElasticNet", "LDA", "QDA"]:
        family_best = cv_results_df[cv_results_df["model_family"] == family]
        if len(family_best) > 0:
            best = family_best.iloc[0]
            print(f"{family}: AUC={best['cv_auc_mean']:.4f}, Params={best['params']}")
# Hai Anh CV notes: 
# Best logistic CV setting: Ridge (L2) with C=50.0 (AUC=0.8449)
# Did Lasso/ElasticNet improve over Ridge?NO - Ridge outperforms both by ~0.0018 AUC. All features are useful; L1 regularization removes valuable information.

#Why Ridge wins: Every feature contributes predictive power. L2 shrinkage preserves all features while controlling overfitting.

#
#%% 15D. Neural network cross-validation / tuning — Owner: Huyen Anh

RUN_NN_CV = False # Set to True to run

if RUN_NN_CV:
    # Goal:
    # Try a small neural network grid.
    # Keep it small first because NN can become slow.

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # Write your CV loop here.
    # Suggested grid:
    # architectures = [(32,), (64, 32), (128, 64)]
    # alphas = [0.0001, 0.001]
    #
    # for arch in architectures:
    #     for alpha in alphas:
    #         candidate = Pipeline(steps=[
    #             ("preprocess", preprocess_scaled),
    #             ("model", MLPClassifier(
    #                 hidden_layer_sizes=arch,
    #                 activation="relu",
    #                 solver="adam",
    #                 alpha=alpha,
    #                 early_stopping=True,
    #                 validation_fraction=0.10,
    #                 max_iter=100,
    #                 random_state=RANDOM_STATE,
    #             )),
    #         ])
    #         scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    #         add_cv_result("Huyen Anh", "Neural Network", {"hidden_layer_sizes": arch, "alpha": alpha}, scores)
    #         print(arch, alpha, scores.mean())
    pass

# Huyen Anh CV notes:
# Best NN CV setting:
# Did larger networks help enough to justify runtime?


#%% 15E. CV summary table

if len(cv_results) > 0:
    cv_results_df = pd.DataFrame(cv_results).sort_values(
        ["owner", "cv_auc_mean"],
        ascending=[True, False],
    ).reset_index(drop=True)

    print(cv_results_df)
else:
    print("No CV results yet. Each owner can turn on their own RUN_*_CV flag.")

# Answer / notes:
# Which settings are worth taking to validation?
#
# → 3 candidates only:
#   1. RF: depth=12, leaf=50, max_features=None  (top CV AUC = 0.9516, primary candidate)
#   2. RF: depth=12, leaf=50, max_features=0.5   (CV AUC = 0.9468, sanity check on max_features)
#   3. KNN: k=51, distance                        (CV AUC = 0.8301, best KNN representative)
#
# Skip depth=16 (identical to 12), sqrt (too weak), leaf=100 (consistently worse),
# and all weaker KNN variants - already settled from earlier validation run.

#%% 16. Build validation leaderboard

# Each owner should append their best result dictionary into model_results.
# Usually use the validation-profit-tuned row, not the theoretical threshold row.

model_results = []

model_results.append(best_knn_tuned)
model_results.append(best_tree_tuned)

# Examples after running model blocks:
# model_results.append(knn_tuned)
# model_results.append(tree_tuned)
# model_results.append(rf_tuned)
# model_results.append(ridge_tuned)
# model_results.append(mlp_tuned)

baseline_rows = [
    {
        "model": "Approve All Baseline",
        "threshold_type": "baseline",
        "net_profit": approve_all_profit,
        "approval_rate": 1.0,
        "approved_default_rate": y_valid.mean(),
    },
    {
        "model": "Deny All Baseline",
        "threshold_type": "baseline",
        "net_profit": deny_all_profit,
        "approval_rate": 0.0,
        "approved_default_rate": np.nan,
    },
]

leaderboard = pd.DataFrame(baseline_rows + model_results)
leaderboard = leaderboard.sort_values("net_profit", ascending=False).reset_index(drop=True)

print(leaderboard)

# Answer / notes:
# Which model is strongest on validation profit?
#
#


#%% 17. Profit curve for finalist model

# After the team chooses one finalist, build the profit curve here.
# Do not do this before the model comparison is clear.

RUN_PROFIT_CURVE = False

if RUN_PROFIT_CURVE:
    # Fill these from the chosen model block.
    # finalist_name = "__________"
    # finalist_prob_default = __________

    # Sort loans from safest to riskiest.
    # Approve progressively.
    # Track cumulative profit.
    # Choose approval depth that maximizes validation profit.
    pass

# Answer / notes:
# Final validation policy: approve if P(default) <= ________
# Approval rate: ________
# Validation profit: ________


#%% 18. ROC, calibration, and error analysis

# These are diagnostic checks after choosing the finalist model.
# Keep them short and focused.

RUN_DIAGNOSTICS = False

if RUN_DIAGNOSTICS:
    # ROC: ranking quality.
    # Calibration: whether predicted probabilities are close to actual default rates.
    # Error analysis: where approved defaults and denied paid loans happen.
    pass

# Answer / notes:
#
#


#%% 19. Final untouched test evaluation

RUN_FINAL_TEST = False

if RUN_FINAL_TEST:
    # Only run this after the team freezes:
    # - feature list
    # - preprocessing choice
    # - model family
    # - hyperparameters
    # - threshold rule

    # Refit finalist model on train + validation.
    # Evaluate once on test.
    # Do not tune after seeing test result.
    pass

# Answer / notes:
# Final test result:
#
#


#%% 20. Save outputs

# Save only after the team has real results.

# leaderboard.to_csv("sba_validation_leaderboard.csv", index=False)
# Add other outputs here:
# - profit curve table
# - calibration table
# - final test result

print("Workflow template finished. Fill model blocks, then save outputs.")
