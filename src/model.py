import joblib
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_squared_error

def train_model(X_prepared, y_labels, random_state=42):
    print("Training RandomForestRegressor model...")
    # Default high-performance parameters
    model = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
    model.fit(X_prepared, y_labels)
    return model

def tune_hyperparameters(X_prepared, y_labels, random_state=42):
    print("Running RandomizedSearchCV hyperparameter tuning (this may take a minute)...")
    param_distribs = {
        'n_estimators': [50, 100, 150, 200],
        'max_features': [4, 6, 8, 10, 12],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5, 10]
    }
    
    forest_reg = RandomForestRegressor(random_state=random_state, n_jobs=-1)
    rnd_search = RandomizedSearchCV(
        forest_reg,
        param_distributions=param_distribs,
        n_iter=10,
        cv=5,
        scoring='neg_root_mean_squared_error',
        random_state=random_state,
        n_jobs=-1
    )
    rnd_search.fit(X_prepared, y_labels)
    print("Best parameters found:", rnd_search.best_params_)
    print("Best CV RMSE: ", -rnd_search.best_score_)
    return rnd_search.best_estimator_

def evaluate_cross_val(model, X_prepared, y_labels, cv=10):
    scores = cross_val_score(
        model,
        X_prepared,
        y_labels,
        scoring="neg_root_mean_squared_error",
        cv=cv
    )
    rmse_scores = -scores
    return rmse_scores

def run_comparative_evaluation(X_prepared, y_labels):
    print("Running comparative model evaluation...")
    
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    }
    
    results = {}
    for name, model in models.items():
        print(f"  Evaluating {name}...")
        scores = cross_val_score(
            model,
            X_prepared,
            y_labels,
            scoring="neg_root_mean_squared_error",
            cv=10,
            n_jobs=-1
        )
        rmse_scores = -scores
        results[name] = {
            "mean": np.mean(rmse_scores),
            "std": np.std(rmse_scores),
            "min": np.min(rmse_scores),
            "max": np.max(rmse_scores)
        }
    return results

def save_artifacts(model, pipeline, model_file="model.pkl", pipeline_file="pipeline.pkl"):
    joblib.dump(model, model_file)
    joblib.dump(pipeline, pipeline_file)
    print(f"Model saved to {model_file}")
    print(f"Pipeline saved to {pipeline_file}")

def load_artifacts(model_file="model.pkl", pipeline_file="pipeline.pkl"):
    if not os.path.exists(model_file) or not os.path.exists(pipeline_file):
        raise FileNotFoundError("Model or pipeline files not found. Please train the model first.")
    model = joblib.load(model_file)
    pipeline = joblib.load(pipeline_file)
    return model, pipeline
