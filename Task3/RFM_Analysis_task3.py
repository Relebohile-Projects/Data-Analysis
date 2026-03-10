# By: Relebohile Motloung
# Task 3: Customer Segmentation Using RFM Analysis
# The data that I used for this task was downloaded from : https://www.kaggle.com/code/serkangzel/customer-segmentation-with-rfm-analysis/input
# For some parts of this exercise I have followed a guide from the jupyter notebook provided in : https://www.kaggle.com/code/serkangzel/customer-segmentation-with-rfm-analysis
# I have also provided the description of the key steps within this task below:
"""
This program analyzes customer purchasing behavior using the RFM (Recency, Frequency, Monetary) model.
The dataset is first cleaned by removing missing customer IDs and invalid values such as negative
quantities or prices. A new feature called TotalPrice is created to represent the total spending
per transaction.

The program then calculates three important customer metrics:
Recency (how recently a customer made a purchase),
Frequency (how often they purchase), and
Monetary (how much money they spend).

Each customer is assigned an RFM score based on these metrics and grouped into different
customer segments such as Loyal Customers, New Customers, At Risk Customers, and Inactive Customers.
Finally, the script visualizes the results using charts and suggests simple marketing strategies
for each customer segment.
"""


# Importing all the necessary libraries

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Loading the dataset

df = pd.read_csv("online_retail_II.csv", encoding="latin1")


print(df.columns) #viewing the columns of this dataset

# Removing any extra spaces in column names
df.columns = df.columns.str.strip()

# Convert InvoiceDate to datetime as it was read as a string, (this was returning an error in my analysis) : 
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])


# Data Cleaning

# Remove rows where Customer ID is missing
df = df.dropna(subset=["Customer ID"])

# Remove cancelled or negative quantities
df = df[df["Quantity"] > 0]

# Remove rows with negative prices
df = df[df["Price"] > 0]

# Feature Engineering

# Calculate total spending per row
df["TotalPrice"] = df["Quantity"] * df["Price"]

# Create RFM metrics

# Reference date (one day after last transaction)
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
    "Invoice": "nunique",
    "TotalPrice": "sum"
})

# Renaming the columns
rfm.rename(columns={
    "InvoiceDate": "Recency",
    "Invoice": "Frequency",
    "TotalPrice": "Monetary"
}, inplace=True)


# RFM Scoring (fixed version)

rfm["R_Score"] = pd.qcut(rfm["Recency"], q=5, duplicates="drop")
rfm["F_Score"] = pd.qcut(rfm["Frequency"], q=5, duplicates="drop")
rfm["M_Score"] = pd.qcut(rfm["Monetary"], q=5, duplicates="drop")

# Convert categories to numbers
rfm["R_Score"] = rfm["R_Score"].cat.codes + 1
rfm["F_Score"] = rfm["F_Score"].cat.codes + 1
rfm["M_Score"] = rfm["M_Score"].cat.codes + 1

# Combine scores
rfm["RFM_Score"] = (
    rfm["R_Score"].astype(str) +
    rfm["F_Score"].astype(str) +
    rfm["M_Score"].astype(str)
)

# Customer Segmentation

def segment_customer(row):

    if row["R_Score"] >= 4 and row["F_Score"] >= 4:
        return "Loyal Customers"

    elif row["R_Score"] >= 4 and row["F_Score"] <= 2:
        return "New Customers"

    elif row["R_Score"] <= 2 and row["F_Score"] >= 4:
        return "At Risk Customers"

    elif row["R_Score"] <= 2:
        return "Inactive Customers"

    else:
        return "Regular Customers"

rfm["Segment"] = rfm.apply(segment_customer, axis=1)


# Marketing Suggestions

marketing = {
"Loyal Customers": "Offer loyalty rewards and VIP discounts",
"New Customers": "Encourage repeat purchases with welcome offers",
"At Risk Customers": "Send targeted promotions to retain them",
"Inactive Customers": "Run re-engagement campaigns",
"Regular Customers": "Promote new products and seasonal sales"
}

rfm["Marketing Strategy"] = rfm["Segment"].map(marketing)

# Visualizations

# Customer segment distribution
plt.figure(figsize=(8,5))
sns.countplot(x="Segment", data=rfm)
plt.title("Customer Segment Distribution")
plt.savefig("customer_segments_distribution.png", dpi=300, bbox_inches="tight")
plt.xticks(rotation=45)
plt.show()

# RFM correlation heatmap
plt.figure(figsize=(6,4))
sns.heatmap(rfm[["Recency","Frequency","Monetary"]].corr(), annot=True)
plt.title("RFM Correlation Heatmap")
plt.savefig("rfm_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()


# Displaying the obtained results

print("\nRFM Table Preview:")
print(rfm.head())
