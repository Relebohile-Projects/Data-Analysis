# By: Relebohile Motloung
# Task 7: Time Series Breakdown of Retail Sales
# Description: Analyzing Walmart retail sales, trends, seasonality, and forecasting


#For some sections of this task I have used the guide provided in : (https://www.kaggle.com/code/aslanahmedov/walmart-sales-forecasting)

#The dataset used in this task was downloaded from : (https://www.kaggle.com/datasets/yasserh/walmart-dataset?select=Walmart.csv)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.api import ExponentialSmoothing

sns.set(style="whitegrid")


# Loading the dataset

df = pd.read_csv("Walmart.csv")


# Cleaning the date Column

df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce') 
df = df.dropna(subset=['Date'])  # drop rows where date could not be parsed


# Aggregate Monthly Sales

df['Month'] = df['Date'].dt.to_period('M')
monthly_sales = df.groupby('Month')['Weekly_Sales'].sum().reset_index()
monthly_sales['Month'] = monthly_sales['Month'].dt.to_timestamp()


# Plotting Overall Trend

plt.figure(figsize=(12,6))
plt.plot(monthly_sales['Month'], monthly_sales['Weekly_Sales'], marker='o')
plt.title('Monthly Total Sales Trend')
plt.xlabel('Month')
plt.ylabel('Total Sales')
plt.savefig("Monthly_Total_Sales_Trend.png", dpi=300, bbox_inches="tight")
plt.show()


# Moving Averages

monthly_sales['MA_3'] = monthly_sales['Weekly_Sales'].rolling(3).mean()
monthly_sales['MA_6'] = monthly_sales['Weekly_Sales'].rolling(6).mean()

plt.figure(figsize=(12,6))
plt.plot(monthly_sales['Month'], monthly_sales['Weekly_Sales'], label='Original')
plt.plot(monthly_sales['Month'], monthly_sales['MA_3'], label='3-Month MA', linestyle='--')
plt.plot(monthly_sales['Month'], monthly_sales['MA_6'], label='6-Month MA', linestyle='--')
plt.title('Monthly Sales with Moving Averages')
plt.xlabel('Month')
plt.ylabel('Total Sales')
plt.legend()
plt.savefig("Monthly_Sales_with_Moving_Averages.png", dpi=300, bbox_inches="tight")
plt.show()


# The breakdown by store
store_sales = df.groupby('Store')['Weekly_Sales'].sum().sort_values(ascending=False)
store_sales.plot(kind='bar', figsize=(12,6), color='skyblue')
plt.title('Total Sales by Store')
plt.ylabel('Sales')
plt.savefig("Total_Sales_by_Store.png", dpi=300, bbox_inches="tight")
plt.show()

# Breakdown by Holiday Weeks
holiday_sales = df.groupby('Holiday_Flag')['Weekly_Sales'].sum()
holiday_sales.plot(kind='bar', figsize=(8,5), color=['orange','green'])
plt.xticks([0,1], ['Non-Holiday', 'Holiday'], rotation=0)
plt.title('Sales: Holiday vs Non-Holiday Weeks')
plt.ylabel('Total Sales')
plt.savefig("Sales_Holiday_vs_Non_Holiday_Weeks", dpi=300, bbox_inches="tight")
plt.show()

# Simple Forecasting

sales_ts = monthly_sales.set_index('Month')['Weekly_Sales']
model = ExponentialSmoothing(sales_ts, trend='add', seasonal='add', seasonal_periods=12)
fit = model.fit()
forecast = fit.forecast(12)

plt.figure(figsize=(12,6))
plt.plot(sales_ts.index, sales_ts, label='Actual')
plt.plot(forecast.index, forecast, label='Forecast', linestyle='--', color='red')
plt.title('Sales Forecast for Next 12 Months')
plt.xlabel('Month')
plt.ylabel('Weekly Sales')
plt.legend()
plt.savefig("Sales_Forecast_for_Next_12_Months", dpi=300, bbox_inches="tight")
plt.show()
