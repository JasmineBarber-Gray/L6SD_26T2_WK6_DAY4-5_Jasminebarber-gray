import pandas as pd
import numpy as np

# Load the dataset
data = pd.read_csv('StudentsPerformance[1].csv')

# Add missing values
data.loc[5, 'math score'] = None

# Add duplicate row
data = pd.concat([data, data.iloc[[0]]], ignore_index=True)

# Add invalid values
data.loc[20, 'reading score'] = -50

# Add outlier
data.loc[30, 'writing score'] = 999

# Add leakage column
data['average score'] = (
    data['math score'] +
    data['reading score'] +
    data['writing score']
) / 3

# display the data types of each column
print("Data types of each column:")
print(data.dtypes)

# display the number of missing values in each column
missing_values = data.isnull().sum()

print("Missing values in each column:")
print(missing_values)

#display the number of duplicate rows in the dataset
duplicate_rows = data.duplicated().sum()

print(f"Number of duplicate rows in the dataset: {duplicate_rows}")

# save the modified dataset to a new CSV file
data.to_csv('New_StudentsPerformance.csv', index=False)

print("Modified dataset saved to 'New_StudentsPerformance.csv'")