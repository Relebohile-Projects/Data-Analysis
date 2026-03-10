# ============================================================
# Exploratory Data Analysis on the Titanic Dataset (I downloaded this data from : https://www.kaggle.com/competitions/titanic/data)

# By: Relebohile Motloung
# ============================================================

# Description:
# In this project I perform an exploratory data analysis (EDA), following a guide from (https://www.kaggle.com/competitions/titanic)
# on the Titanic dataset. The goal is to explore the dataset,
# clean missing values, and identify patterns related to
# passenger survival. I analyze variables such as passenger
# class, gender, age, and fare to see how they relate to the
# likelihood of survival. I also create several visualizations
# such as bar plots, histograms, and heatmaps to better
# understand the relationships within the data.

# Here I am importing all the necessary libraries that I will
# use for data analysis and visualization.
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Setting a simple style for the plots so they look cleaner
sns.set_style("whitegrid")




##################################################################
# Reading / Opening the files
###################################################################


# Here I define the path to the folder that contains the dataset
data_path = "titanic/"

# Here I load the CSV files into pandas DataFrames
train = pd.read_csv(data_path + "train.csv")
test = pd.read_csv(data_path + "test.csv")
gender = pd.read_csv(data_path + "gender_submission.csv")

# Printing the shape of the datasets to see how many rows and columns they contain
print("\nTrain dataset shape:", train.shape)
print("Test dataset shape:", test.shape)

# Displaying the first few rows of the training dataset
print("\nFirst 5 rows of the train dataset:")
print(train.head())






##################################################################
# Understanding the dataset
##################################################################


# Here I check the structure of the dataset including
# column names, data types and missing values
print("\nDataset information:")
print(train.info())

# Here I generate summary statistics for the numerical columns
print("\nSummary statistics:")
print(train.describe())




##################################################################
# Checking for missing values
##################################################################

# Here I check which columns contain missing values
print("\nMissing values in each column:")
print(train.isnull().sum())




##################################################################
# Cleaning the data
##################################################################

# Here I fill missing values in the Age column using the median age
# because it is less affected by extreme values
train["Age"].fillna(train["Age"].median(), inplace=True)

# Here I fill missing values in the Embarked column using
# the most common port (mode)
train["Embarked"].fillna(train["Embarked"].mode()[0], inplace=True)

# The Cabin column has too many missing values, so I remove it
train.drop("Cabin", axis=1, inplace=True)

# Here I convert some columns into categorical data types
# since they represent categories rather than numbers
train["Sex"] = train["Sex"].astype("category")
train["Embarked"] = train["Embarked"].astype("category")

# Checking again to confirm that missing values have been handled
print("\nMissing values after cleaning:")
print(train.isnull().sum())




##################################################################
# Exploring survival statistics
##################################################################

# Here I count how many passengers survived and how many did not
print("\nSurvival count:")
print(train["Survived"].value_counts())

# Calculating the overall survival rate
print("\nOverall survival rate:", train["Survived"].mean())

# Here I analyze survival rate based on gender
print("\nSurvival rate by gender:")
print(train.groupby("Sex")["Survived"].mean())

# Here I analyze survival rate based on passenger class
print("\nSurvival rate by passenger class:")
print(train.groupby("Pclass")["Survived"].mean())




##################################################################
# Data Visualization
##################################################################

# Plotting the number of passengers who survived vs those who did not
plt.figure()
sns.countplot(x="Survived", data=train)
plt.title("Survival Count")
plt.savefig("Survival_Count.png")
plt.show()

# Plotting survival rate by gender
plt.figure()
sns.barplot(x="Sex", y="Survived", data=train)
plt.title("Survival Rate by Gender")
plt.savefig("Survival_Rate_Gender.png")
plt.show()

# Plotting survival rate by passenger class
plt.figure()
sns.barplot(x="Pclass", y="Survived", data=train)
plt.title("Survival Rate by Passenger Class")
plt.savefig("Survival_Rate_Passenger_Class.png")
plt.show()

# Visualizing the age distribution of passengers
plt.figure()
sns.histplot(train["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("Age_Distribution.png")
plt.show()

# Visualizing the fare distribution
plt.figure()
sns.histplot(train["Fare"], bins=30, kde=True)
plt.title("Fare Distribution")
plt.savefig("Fare_Distribution.png")
plt.show()




##################################################################
# Correlation Analysis
##################################################################

# Here I calculate correlations between numerical variables
corr = train.corr(numeric_only=True)

# Plotting a heatmap to visualize correlations
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()
##################################################################
# Bonus Visualization
##################################################################

# Creating a pivot table to analyze survival by gender and class
pivot = train.pivot_table(values="Survived", index="Sex", columns="Pclass")

# Plotting the survival rates using a heatmap
plt.figure()
sns.heatmap(pivot, annot=True, cmap="YlGnBu")
plt.title("Survival Heatmap (Sex vs Class)")
plt.savefig("Survival_Heatmap.png")

# Displaying all plots
#plt.show()


# Final message to indicate the analysis has finished
print("\nExploratory Data Analysis completed successfully.")
