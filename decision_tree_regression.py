"""
Task 1 - Decision Tree Regression

This code trains a Decision Tree model to predict health risk scores
from inputs like PM2.5, N02, and CO2, and weather conditions.
It also evaluates the model using Mean Squared Error and R-squared metrics.
"""

import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Load the dataset

file_path = "DQN1 Dataset.csv"
data = pd.read_csv(file_path)

# Step 2: Select input features and target variable

features = ['pm2.5', 'no2', 'co2', 'temp', 'humidity', 'windspeed']
target = 'healthRiskScore'

X = data[features]
y = data[target]

# Step 3: Split data into training and testing sets
# 80 % of the data is used for training and 20% for testing.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Step 4: Initialize and train model

model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# Step 5: Make predictions

y_pred = model.predict(X_test)

# Step 6: Evaluate the model

# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)

# R-squared Score

r2 = r2_score(y_test, y_pred)

# Step 7: Display results

print("Decision Tree Regression model was trained successfully.")
print(f"Sample predictions:", y_pred[:5])
print(f"Mean Squared Error (MSE): {mse:.3f}")
print(f"R-squared (R²): {r2:.3f}")