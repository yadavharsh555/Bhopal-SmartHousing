import argparse
import os
import sys
import pandas as pd
from generate_bhopal_data import generate_data
from src.data import load_housing_data, split_train_test, prepare_inference_input, save_predictions
from src.pipeline import build_pipeline
from src.model import train_model, tune_hyperparameters, run_comparative_evaluation, save_artifacts, load_artifacts
from src.server import start_server

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"
DATA_FILE = "bhopal_housing.csv"

def main():
    parser = argparse.ArgumentParser(description="Bhopal Housing Price Prediction CLI")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate-data", action="store_true", help="Generate synthetic Bhopal housing dataset.")
    group.add_argument("--train", "-t", action="store_true", help="Train the Random Forest model on the dataset.")
    group.add_argument("--eval", "-e", action="store_true", help="Evaluate multiple algorithms (Linear Regression, Decision Tree, Random Forest) via Cross-Validation.")
    group.add_argument("--predict", "-p", action="store_true", help="Run batch inference on an input CSV file.")
    group.add_argument("--serve", "-s", action="store_true", help="Run the local interactive web dashboard and API server.")
    
    parser.add_argument("--tune", action="store_true", help="Used with --train. Run RandomizedSearchCV for hyperparameter tuning.")
    parser.add_argument("--input", default="input.csv", help="Input CSV file for batch inference (default: input.csv).")
    parser.add_argument("--output", default="output.csv", help="Output CSV file for inference results (default: output.csv).")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the dashboard server on (default: 8000).")
    parser.add_argument("--samples", type=int, default=10000, help="Number of samples to generate (default: 10000).")

    args = parser.parse_args()

    # 1. Generate Data
    if args.generate_data:
        print(f"Generating synthetic Bhopal housing dataset ({args.samples} samples)...")
        generate_data(num_samples=args.samples, output_file=DATA_FILE)
        return

    # 2. Train Model
    if args.train:
        if not os.path.exists(DATA_FILE):
            print(f"Dataset '{DATA_FILE}' not found. Generating it first...")
            generate_data(num_samples=10000, output_file=DATA_FILE)
            
        housing = load_housing_data(DATA_FILE)
        train_set, test_set = split_train_test(housing)
        
        # Prepare inputs for future batch inference verification
        prepare_inference_input(test_set, input_file="input.csv")
        
        # Separate features and target
        y_train = train_set["median_house_value"].copy()
        X_train = train_set.drop("median_house_value", axis=1)
        
        # Identify columns
        num_cols = X_train.drop("lake_proximity", axis=1).columns.tolist()
        cat_cols = ["lake_proximity"]
        
        # Build pipeline and transform
        pipeline = build_pipeline(num_cols, cat_cols)
        X_train_prepared = pipeline.fit_transform(X_train)
        
        # Train
        if args.tune:
            model = tune_hyperparameters(X_train_prepared, y_train)
        else:
            model = train_model(X_train_prepared, y_train)
            
        # Save artifacts
        save_artifacts(model, pipeline, MODEL_FILE, PIPELINE_FILE)
        print("Training complete. Models saved successfully.")
        return

    # 3. Evaluate algorithms
    if args.eval:
        if not os.path.exists(DATA_FILE):
            print(f"Dataset '{DATA_FILE}' not found. Generating it first...")
            generate_data(num_samples=10000, output_file=DATA_FILE)
            
        housing = load_housing_data(DATA_FILE)
        train_set, _ = split_train_test(housing)
        
        y_train = train_set["median_house_value"].copy()
        X_train = train_set.drop("median_house_value", axis=1)
        
        num_cols = X_train.drop("lake_proximity", axis=1).columns.tolist()
        cat_cols = ["lake_proximity"]
        
        pipeline = build_pipeline(num_cols, cat_cols)
        X_train_prepared = pipeline.fit_transform(X_train)
        
        results = run_comparative_evaluation(X_train_prepared, y_train)
        
        # Output results nicely
        print("\n" + "="*70)
        print(f"{'Model Performance Comparison (10-fold CV RMSE in INR Lakhs)':^70}")
        print("="*70)
        print(f"{'Model Name':<30} | {'Mean RMSE':<12} | {'Std Dev':<10} | {'Range (Min - Max)':<18}")
        print("-"*70)
        for model_name, stats in results.items():
            print(f"{model_name:<30} | {stats['mean']:<12.4f} | {stats['std']:<10.4f} | {stats['min']:.2f} - {stats['max']:.2f}")
        print("="*70)
        return

    # 4. Predict (Inference)
    if args.predict:
        if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
            print("Model/pipeline artifacts not found. Please train the model first by running:")
            print("  python main.py --train")
            sys.exit(1)
            
        if not os.path.exists(args.input):
            print(f"Input file '{args.input}' not found. Creating it from the test set...")
            if os.path.exists(DATA_FILE):
                housing = load_housing_data(DATA_FILE)
                _, test_set = split_train_test(housing)
                prepare_inference_input(test_set, input_file=args.input)
            else:
                print("Cannot generate input.csv. Please generate data and train first.")
                sys.exit(1)
                
        input_data = pd.read_csv(args.input)
        print(f"Loading model and running prediction on {len(input_data)} records...")
        
        model, pipeline = load_artifacts(MODEL_FILE, PIPELINE_FILE)
        transformed_input = pipeline.transform(input_data)
        predictions = model.predict(transformed_input)
        
        save_predictions(input_data, predictions, args.output)
        return

    # 5. Serve dashboard
    if args.serve:
        if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
            print("Warning: Model artifacts not found. Launching server, but prediction features will be disabled.")
            print("To enable predictions, exit (Ctrl+C), run 'python main.py --train', then restart the server.")
            
        start_server(port=args.port, model_file=MODEL_FILE, pipeline_file=PIPELINE_FILE)

if __name__ == "__main__":
    main()