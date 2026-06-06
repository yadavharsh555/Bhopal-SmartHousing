import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

class CombinedAttributesAdder(BaseEstimator, TransformerMixin):
    def __init__(self, add_bedrooms_per_room=True, rooms_ix=3, bedrooms_ix=4, population_ix=5, households_ix=6):
        self.add_bedrooms_per_room = add_bedrooms_per_room
        self.rooms_ix = rooms_ix
        self.bedrooms_ix = bedrooms_ix
        self.population_ix = population_ix
        self.households_ix = households_ix
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        # Determine if X is a DataFrame or a numpy array
        if hasattr(X, "iloc"):
            rooms = X.iloc[:, self.rooms_ix].values
            bedrooms = X.iloc[:, self.bedrooms_ix].values
            population = X.iloc[:, self.population_ix].values
            households = X.iloc[:, self.households_ix].values
            X_arr = X.values
        else:
            rooms = X[:, self.rooms_ix]
            bedrooms = X[:, self.bedrooms_ix]
            population = X[:, self.population_ix]
            households = X[:, self.households_ix]
            X_arr = X
            
        # Feature calculations
        # Avoid zero division issues
        h_safe = np.where(households > 0, households, 1)
        rooms_per_household = rooms / h_safe
        population_per_household = population / h_safe
        
        if self.add_bedrooms_per_room:
            r_safe = np.where(rooms > 0, rooms, 1)
            bedrooms_per_room = bedrooms / r_safe
            # handle NaN values that might be present before imputer if placed earlier,
            # or from division by zero
            bedrooms_per_room = np.nan_to_num(bedrooms_per_room)
            return np.c_[X_arr, rooms_per_household, population_per_household, bedrooms_per_room]
        else:
            return np.c_[X_arr, rooms_per_household, population_per_household]

def build_pipeline(num_attributes, cat_attributes):
    # Dynamically find column indices from the lists of attributes
    rooms_ix = num_attributes.index("total_rooms")
    bedrooms_ix = num_attributes.index("total_bedrooms")
    population_ix = num_attributes.index("population")
    households_ix = num_attributes.index("households")
    
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("attribs_adder", CombinedAttributesAdder(
            add_bedrooms_per_room=True,
            rooms_ix=rooms_ix,
            bedrooms_ix=bedrooms_ix,
            population_ix=population_ix,
            households_ix=households_ix
        )),
        ("scaler", StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attributes),
        ("cat", cat_pipeline, cat_attributes)
    ])
    
    return full_pipeline
