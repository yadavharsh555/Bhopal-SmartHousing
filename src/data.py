import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedShuffleSplit

def load_housing_data(filepath="bhopal_housing.csv"):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file {filepath} not found. Please generate the data first.")
    return pd.read_csv(filepath)

def split_train_test(housing, test_size=0.2, random_state=42):
    # Categorize income to ensure stratified splitting
    # Bhopal incomes are generally 1.5 - 30.0 Lakhs.
    housing['income_cat'] = pd.cut(
        housing['median_income'],
        bins=[0.0, 4.0, 8.0, 12.0, 16.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )
    
    split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    
    train_set, test_set = None, None
    for train_index, test_index in split.split(housing, housing['income_cat']):
        train_set = housing.iloc[train_index].drop("income_cat", axis=1).copy()
        test_set = housing.iloc[test_index].drop("income_cat", axis=1).copy()
        
    return train_set, test_set

def prepare_inference_input(test_set, input_file="input.csv"):
    # Save the features (with or without house value, we keep it for reference or comparison)
    # To simulate real inference, we drop target column in the input file so predictions are truly tested.
    inference_df = test_set.copy()
    if "median_house_value" in inference_df.columns:
        # Save a copy with the actual label for verification if needed, but drop it for inference
        inference_df = inference_df.drop("median_house_value", axis=1)
    inference_df.to_csv(input_file, index=False)
    print(f"Saved inference test input to {input_file}")

def save_predictions(input_df, predictions, output_file="output.csv"):
    output_df = input_df.copy()
    output_df['median_house_value'] = np.round(predictions, 2)
    output_df.to_csv(output_file, index=False)
    print(f"Inference complete. Results saved to {output_file}")
