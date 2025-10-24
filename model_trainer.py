import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Ignore the 'max_features' warning in GridSearchCV for older sklearn versions
warnings.filterwarnings('ignore', category=FutureWarning)

def load_data():
    """Loads the diabetes dataset and prepares the DataFrame."""
    print("1. Loading and preparing data...")
    dataset = load_diabetes(as_frame=True)
    
    # The diabetes dataset features are already mean-centered and scaled.
    X = dataset.frame.drop(columns=['target'])
    y = dataset.target
    
    # Check the data normalization details from the description
    # print(dataset.DESCR) 
    
    return X, y, dataset.feature_names

def train_model(X_train, y_train):
    """
    Performs GridSearchCV to find the best Decision Tree Regressor model.
    """
    print("2. Starting Hyperparameter Tuning (GridSearchCV)...")
    
    # Define the parameter grid based on the notebook's input
    param_grid = {
        'criterion': ['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
        'splitter': ['best', 'random'],
        'max_depth': [1, 2, 3, 4, 5, 10], # Limiting the search space slightly for speed/relevance
        'max_features': ['sqrt', 'log2'] # Removed 'auto' as it's deprecated in newer sklearn
    }
    
    # Initialize the base regressor
    regressor = DecisionTreeRegressor(random_state=42)
    
    # Initialize GridSearchCV
    grid_search = GridSearchCV(
        estimator=regressor, 
        param_grid=param_grid, 
        cv=5, 
        scoring='neg_mean_squared_error',
        n_jobs=-1, # Use all available cores
        verbose=2
    )
    
    # Fit the grid search to the training data
    grid_search.fit(X_train, y_train)
    
    print("\n   Tuning complete.")
    print(f"   Best Parameters found: {grid_search.best_params_}")
    
    # Get the best estimator
    best_regressor = grid_search.best_estimator_
    
    return best_regressor, grid_search.best_params_

def evaluate_and_save(model, X_test, y_test, best_params, feature_names):
    """
    Evaluates the model on the test set and saves it.
    """
    print("\n3. Evaluating Model and Saving...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"\n--- Model Performance on Test Set ---")
    print(f"R-squared (R2): {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"-----------------------------------\n")

    # Save the trained model
    model_filepath = 'final_model.pkl'
    try:
        with open(model_filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"✅ Successfully saved the trained model to '{model_filepath}'")
    except Exception as e:
        print(f"❌ Error saving the model: {e}")
        
    # Also save the feature names (important for Streamlit app to map inputs)
    feature_info = {
        'feature_names': feature_names,
        'best_params': best_params
    }
    with open('feature_info.pkl', 'wb') as f:
        pickle.dump(feature_info, f)
    
if __name__ == '__main__':
    # Set a consistent random state for reproducibility
    RANDOM_STATE = 42 
    np.random.seed(RANDOM_STATE)
    
    # 1. Load Data
    X, y, feature_names = load_data()
    
    # 2. Split Data (using same test_size as notebook)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE
    )
    
    # 3. Train Model
    best_model, best_params = train_model(X_train, y_train)
    
    # 4. Evaluate and Save
    evaluate_and_save(best_model, X_test, y_test, best_params, feature_names)
