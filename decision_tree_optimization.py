"""
Task 2 - Decision Tree Optimization

This code optimizes a Decision Tree Regression model using GridSearchCV
and Cost Complexity pruning. It also applies regularization through maximum
tree depth and minimum samples per leaf, and ensemble learning techniques for 
performance comparison with the baseline model. The goal is to improve prediction 
of health risk scores based on environmental and weather data.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset

file_path = "DQN1 Dataset.csv"
data = pd.read_csv(file_path)

# Select input features and target variable

features = ['pm2.5', 'no2', 'co2', 'temp', 'humidity', 'windspeed']
target = 'healthRiskScore'

X = data[features]
y = data[target]

# Split data into training and testing sets
# 80 % of the data is used for training and 20% for testing.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Initialize, train baseline model, make predictions, and evaluate model (Task 1)

baseline_model = DecisionTreeRegressor(random_state=42)
baseline_model.fit(X_train, y_train)

# Predictions

baseline_predictions = baseline_model.predict(X_test)

# Evaluation
# Mean Squared Error

baseline_mse = mean_squared_error(y_test, baseline_predictions)

# R-squared Score

baseline_r2 = r2_score(y_test, baseline_predictions)

# Baseline Model Evaluation Results

print("\nBaseline Decision Tree Performance")
print(f"Mean Squared Error (MSE): {baseline_mse:.3f}")
print(f"R-squared (R²): {baseline_r2:.3f}")

# OPTIMIZATION TECHNIQUE 1:
# Hyperparameter Tuning with GridSearchCV
# Define hyperparameter grid for optimization

param_grid = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# Apply GridSearchCV  and Cross-validation for optimization

grid_search = GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='neg_mean_squared_error'
)

grid_search.fit(X_train, y_train)

# Train optimized Decision Tree model

optimized_model = grid_search.best_estimator_

# Make predictions with optimized model

optimized_predictions = optimized_model.predict(X_test)

# Evaluate optimized model

# Mean Squared Error
optimized_mse = mean_squared_error(y_test, optimized_predictions)

# R-squared Score

optimized_r2 = r2_score(y_test, optimized_predictions)

# Display results

print("\nOptimized Decision Tree Performance:")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Mean Squared Error (MSE): {optimized_mse:.3f}")
print(f"R-squared (R²): {optimized_r2:.3f}")

# OPTIMIZATION TECHNIQUE 2:
# Cost Complexity Pruning (Tree Pruning Optimization)
# Apply Cost Complexity Pruning to reduce overfitting

# Define different pruning strength values to test

ccp_alphas = [0.0, 0.001, 0.005, 0.01, 0.02]

# Initialize variables to track the best pruned model

best_pruned_model = None
best_pruned_r2 = -1
best_alpha = None
best_pruned_mse = None

# Train and evaluate a pruned Decision Tree for each alpha value

for alpha in ccp_alphas:

    # Initialize Decision Tree model with pruning parameter

    pruned_model = DecisionTreeRegressor(
        random_state=42,
        ccp_alpha=alpha
    )

    # Train the pruned model

    pruned_model.fit(X_train, y_train)

    # Make predictions

    pruned_predictions = pruned_model.predict(X_test)

    # Evaluate the pruned model

    # Mean Squared Error

    mse = mean_squared_error(y_test, pruned_predictions)

    # R-squared Score

    r2 = r2_score(y_test, pruned_predictions)

    # Keep the best performing pruned model based on R-squared Score

    if r2 > best_pruned_r2:
        best_pruned_r2 = r2
        best_pruned_mse = mse
        best_alpha = alpha
        best_pruned_model = pruned_model

# Display results

print("\nPruned Decision Tree Performance:")
print(f"Best ccp_alpha: {best_alpha}")
print(f"Mean Squared Error (MSE): {best_pruned_mse:.3f}")
print(f"R-squared (R²): {best_pruned_r2:.3f}")


# REGULARIZATION METHODS
# Apply regularization to reduce overfitting
# Regularized Decision Tree
# Regularization methods applied:
# 1. Limiting tree depth (Maximum tree depth)
# 2. Limiting samples per leaf (Minimum samples per leaf)
# Note: Regularization parameters match the best values identified by GridSearchCV

regularized_model = DecisionTreeRegressor(
    random_state=42,
    max_depth=10,
    min_samples_leaf=4
)

# Train the regularized model

regularized_model.fit(X_train, y_train)

# Make predictions

regularized_predictions = regularized_model.predict(X_test)

# Evaluate the regularized model

# Mean Squared Error

regularized_mse = mean_squared_error(y_test, regularized_predictions)

# R-squared Score

regularized_r2 = r2_score(y_test, regularized_predictions)

# Display results

print("\nRegularized Decision Tree Performance:")
print(f"Mean Squared Error (MSE): {regularized_mse:.3f}")
print(f"R-squared (R²): {regularized_r2:.3f}")


# ENSEMBLE LEARNING TECHNIQUES

# ENSEMBLE LEARNING TECHNIQUE 1:
# Random Forest Regression

# Initialize Random Forest Regression model

random_forest_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=6,
    random_state=42
)

# Train the Random Forest Regression model

random_forest_model.fit(X_train, y_train)

# Make predictions

random_forest_predictions = random_forest_model.predict(X_test)

# Evaluate the Random Forest Regression model

# Mean Squared Error

random_forest_mse = mean_squared_error(y_test, random_forest_predictions)

# R-squared Score

random_forest_r2 = r2_score(y_test, random_forest_predictions)

# Display Results

print("\nRandom Forest Regression Performance:")
print(f"Mean Squared Error (MSE): {random_forest_mse:.3f}")
print(f"R-squared (R²): {random_forest_r2:.3f}")

# ENSEMBLE LEARNING TECHNIQUE 2:
# Gradient Boosting Regression

# Initialize the Gradient Boosting Regression model

gradient_boosting_model = GradientBoostingRegressor(
    n_estimators=100,
    max_depth=6,
    min_samples_leaf=10,
    learning_rate=0.1,
    random_state=42
)

# Train the Gradient Boosting Regression model

gradient_boosting_model.fit(X_train, y_train)

# Make predictions

gradient_boosting_predictions = gradient_boosting_model.predict(X_test)

# Evaluate the Gradient Boosting Regression model

# Mean Squared Error

gradient_boosting_mse = mean_squared_error(y_test, gradient_boosting_predictions)

# R-squared Score

gradient_boosting_r2 = r2_score(y_test, gradient_boosting_predictions)

# Display Results

print("\nGradient Boosting Regression Performance:")
print(f"Mean Squared Error (MSE): {gradient_boosting_mse:.3f}")
print(f"R-squared (R²): {gradient_boosting_r2:.3f}")

# Model Comparison

print("\nPerformance Comparison Summary:")
print(f"Baseline -> MSE: {baseline_mse:.3f}, R²: {baseline_r2:.3f}")
print(f"Optimized (GridSearch) -> MSE: {optimized_mse:.3f}, R²: {optimized_r2:.3f}")
print(f"Pruned -> MSE: {best_pruned_mse:.3f}, R²: {best_pruned_r2:.3f}")
print(f"Regularized -> MSE: {regularized_mse:.3f}, R²: {regularized_r2:.3f}")
print(f"Random Forest -> MSE: {random_forest_mse:.3f}, R²: {random_forest_r2:.3f}")
print(f"Gradient Boosting -> MSE: {gradient_boosting_mse:.3f}, R²: {gradient_boosting_r2:.3f}\n")