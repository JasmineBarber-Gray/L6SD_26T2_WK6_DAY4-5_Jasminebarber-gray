import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Load the dataset
data = pd.read_csv('New_StudentsPerformance.csv')

# handle Null values
data['reading score'] = data['reading score'].fillna(data['reading score'].median())
data['writing score'] = data['writing score'].fillna(data['writing score'].median())

# create target variable
data['average score'] = (
    data['math score'] +
    data['reading score'] +
    data['writing score']
) / 3

# convert categorical variables to numeric
data['gender'] = data['gender'].map({'male': 0,'female': 1})

data['test preparation course'] = data['test preparation course'].map({'none': 0,'completed': 1})

# remove unnecessary data
data = data.drop(columns=['parental level of education', 'lunch'])

# remove missing values
data = data.dropna(subset=['average score'])

# Remove duplicate rows
data = data.drop_duplicates()

# Remove invalid values
for column in ['math score', 'reading score', 'writing score']:
    data = data[data[column] >= 0]
    data = data[data[column] <= 100]

# Remove outliers
for column in ['math score', 'reading score', 'writing score']:
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    
    IQR = Q3 - Q1
    
    lower = Q1 - (1.5 * IQR)
    upper = Q3 + (1.5 * IQR)
    
    data = data[(data[column] >= lower) & (data[column] <= upper)]

# features and target variable
X = data[['gender',
          'test preparation course',
          'math score',
          'reading score',
          'writing score']].copy()

y = data['average score']

# split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42),
    'Random Forest Regressor': RandomForestRegressor(random_state=42)
}

best_model = None
best_r2 = -999
best_name = ""

# Train and evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    
    
    mse = mean_squared_error(y_test, predictions)
    
    rmse = np.sqrt(mse)
    
    r2 = r2_score(y_test, predictions)
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_name = name
    
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("MAE :", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R²  :", round(r2, 4))
    
joblib.dump(best_model, "BestStudentModel.pkl")

print("\nBest Model:", best_name)
print("Best R²:", round(best_r2, 4))