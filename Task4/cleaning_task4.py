# By: Relebohile Motloung


# Description:
# This script performs data cleaning, categorical handling, and basic visualization
# of the Kaggle Survey dataset (2017–2021). It fills missing values, removes duplicates,
# encodes categorical data, and generates insights about respondents.

#I have downloaded the data file from : https://www.kaggle.com/datasets/andradaolteanu/kaggle-data-science-survey-20172021

#However, I am only using 8 columns of this dataset, just to make the analysis easier analysis easier, as I am struggling to work with a large dataset from my local storage.

#For some sections of this task I have used the guide provided in : (https://www.kaggle.com/datasets/andradaolteanu/kaggle-data-science-survey-20172021)

# Here I am importing all the necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


##################################################################
# Reading / Opening the dataset
##################################################################

# The second row in the dataset contains the full survey questions,
# so I skip it and only keep the variable names (Q1, Q2, Q3, Q4,Q5, Q8)

df = pd.read_csv("kaggle_survey_2017_2021.csv", skiprows=[1])

# Display the first rows of the dataset
print(df.head())


##################################################################
# Inspecting the dataset
##################################################################

# Checking the shape of the dataset
print("Dataset shape:", df.shape)

# Checking column information
print(df.info())

# Checking missing values
print(df.isnull().sum())


##################################################################
# Cleaning column names
##################################################################

# Removing spaces and special characters from column names
df.columns = df.columns.str.replace(" ", "_")
df.columns = df.columns.str.replace("?", "")
df.columns = df.columns.str.replace("(", "")
df.columns = df.columns.str.replace(")", "")


##################################################################
# Handling missing values
##################################################################

# Filling missing values with "Unknown"
df = df.fillna("Unknown")


##################################################################
# Removing duplicate responses
##################################################################

df = df.drop_duplicates()

print("Dataset shape after removing duplicates:", df.shape)


##################################################################
# Selecting important columns for analysis
##################################################################

# I select only the main demographic columns to make analysis easier

columns = [
    "Q1",   # Age
    "Q2",   # Gender
    "Q3",   # Country
    "Q4",   # Education level
    "Q5",   # Job role
    "Q8"    # Programming language recommendation
]

survey = df[columns]



##################################################################
# Encoding categorical variables
##################################################################


# Encoding gender into numerical values

gender_mapping = {
    "Man": 0,
    "Woman": 1,
    "Nonbinary": 2,
    "Prefer not to answer": 3,
    "Unknown": 4
}

survey["Gender_Encoded"] = survey["Q2"].map(gender_mapping)


##################################################################
# Generating insights
##################################################################

print("\nTop Age Groups:")
print(survey["Q1"].value_counts().head())


print("\nGender Distribution:")
print(survey["Q2"].value_counts())


print("\nTop Countries:")
print(survey["Q3"].value_counts().head(10))


print("\nMost Recommended Programming Languages:")
print(survey["Q8"].value_counts().head())


print("\nMost Common Job Roles:")
print(survey["Q5"].value_counts().head())


##################################################################
# Visualization: Top 5 Programming Languages
##################################################################

plt.figure(figsize=(8,5))

survey["Q8"].value_counts().head(5).plot(kind="bar")

plt.title("Top Programming Languages Recommended for Data Science")
plt.xlabel("Programming Language")
plt.ylabel("Number of Respondents")
plt.savefig("Top_Programming_Languages_Recommended.png", dpi=300, bbox_inches="tight")
plt.show()


##################################################################
# Visualization: Age Distribution
##################################################################

plt.figure(figsize=(8,5))

sns.countplot(data=survey, x="Q1")

plt.title("Age Distribution of Respondents")
plt.xticks(rotation=45)
plt.savefig("Age_Distribution_of_Respondents.png", dpi=300, bbox_inches="tight")
plt.show()
