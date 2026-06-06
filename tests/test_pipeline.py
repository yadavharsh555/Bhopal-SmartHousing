import unittest
import numpy as np
import pandas as pd
from src.pipeline import CombinedAttributesAdder, build_pipeline

class TestPipeline(unittest.TestCase):
    
    def setUp(self):
        # Create dummy data representing numerical features
        # Columns: longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income
        self.num_cols = [
            'longitude', 'latitude', 'housing_median_age', 'total_rooms', 
            'total_bedrooms', 'population', 'households', 'median_income'
        ]
        self.cat_cols = ['lake_proximity']
        
        self.dummy_df = pd.DataFrame({
            'longitude': [77.41, 77.45],
            'latitude': [23.25, 23.20],
            'housing_median_age': [10.0, 25.0],
            'total_rooms': [1000.0, 500.0],
            'total_bedrooms': [200.0, np.nan],  # includes missing value
            'population': [400.0, 150.0],
            'households': [180.0, 50.0],
            'median_income': [8.5, 4.2],
            'lake_proximity': ['NEAR BHOJTAL', 'INLAND']
        })

    def test_combined_attributes_adder_shape(self):
        # Extract numerical features
        X_num = self.dummy_df[self.num_cols].values
        
        # Test with add_bedrooms_per_room=True (should add 3 columns: rooms_per_h, pop_per_h, bedrooms_per_room)
        adder = CombinedAttributesAdder(
            add_bedrooms_per_room=True,
            rooms_ix=3, bedrooms_ix=4, population_ix=5, households_ix=6
        )
        
        # We need to fill na first because division of nan by other values yields nan, but doesn't crash.
        # Adder should execute cleanly.
        X_transformed = adder.transform(X_num)
        
        # Shape check: original (2, 8) -> transformed (2, 11)
        self.assertEqual(X_transformed.shape, (2, 11))
        
        # Check calculation logic for first row:
        # total_rooms / households = 1000 / 180 = 5.5555...
        self.assertAlmostEqual(X_transformed[0, 8], 1000.0 / 180.0)
        # population / households = 400 / 180 = 2.2222...
        self.assertAlmostEqual(X_transformed[0, 9], 400.0 / 180.0)
        # total_bedrooms / total_rooms = 200 / 1000 = 0.2
        self.assertAlmostEqual(X_transformed[0, 10], 200.0 / 1000.0)

    def test_combined_attributes_adder_no_bedrooms(self):
        X_num = self.dummy_df[self.num_cols].values
        
        # Test with add_bedrooms_per_room=False (should add 2 columns)
        adder = CombinedAttributesAdder(
            add_bedrooms_per_room=False,
            rooms_ix=3, bedrooms_ix=4, population_ix=5, households_ix=6
        )
        X_transformed = adder.transform(X_num)
        
        # Shape check: original (2, 8) -> transformed (2, 10)
        self.assertEqual(X_transformed.shape, (2, 10))

    def test_full_pipeline_execution(self):
        pipeline = build_pipeline(self.num_cols, self.cat_cols)
        
        # Fit and transform dummy dataframe
        X_prepared = pipeline.fit_transform(self.dummy_df)
        
        # Should execute successfully without errors
        # Number of output features: 
        # Numeric: 8 features + 3 engineered = 11 features
        # Categorical: 2 unique categories in dummy dataset ('NEAR BHOJTAL', 'INLAND') -> OneHotEncoder creates 2 columns
        # Total = 13 columns
        self.assertEqual(X_prepared.shape, (2, 13))

if __name__ == '__main__':
    unittest.main()
