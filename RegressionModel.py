import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load the dataset
data = pd.read_csv('StudentPerformance[1].csv')

# Preprocess the data
# Handle missing values (if any)
data = data.dropna()

