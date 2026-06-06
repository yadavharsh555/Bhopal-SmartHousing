import numpy as np
import pandas as pd
import os

def generate_data(num_samples=10000, output_file="bhopal_housing.csv"):
    np.random.seed(42)
    
    # 1. Geographic coordinates around Bhopal
    # Bhopal city coordinates: Lat ~23.25, Lon ~77.41
    lat = np.random.uniform(23.15, 23.32, num_samples)
    lon = np.random.uniform(77.30, 77.52, num_samples)
    
    # Coordinates of key landmarks (lakes and premium residential area)
    bhojtal_center = (23.25, 77.34)      # Upper Lake (Bhojtal)
    lower_lake_center = (23.25, 77.41)   # Lower Lake
    shahpura_lake_center = (23.21, 77.43) # Shahpura Lake / Arera Colony
    arera_colony_center = (23.21, 77.43)  # Arera Colony (Premium area)
    karond_outskirts = (23.30, 77.38)     # Outskirts (Northern)
    
    # Calculate distances to landmarks (in degrees, approximate Euclidean)
    dist_bhojtal = np.sqrt((lat - bhojtal_center[0])**2 + (lon - bhojtal_center[1])**2)
    dist_lower_lake = np.sqrt((lat - lower_lake_center[0])**2 + (lon - lower_lake_center[1])**2)
    dist_shahpura = np.sqrt((lat - shahpura_lake_center[0])**2 + (lon - shahpura_lake_center[1])**2)
    dist_arera = np.sqrt((lat - arera_colony_center[0])**2 + (lon - arera_colony_center[1])**2)
    dist_karond = np.sqrt((lat - karond_outskirts[0])**2 + (lon - karond_outskirts[1])**2)
    
    # 2. Determine Lake Proximity category
    lake_proximity = []
    for i in range(num_samples):
        d_b = dist_bhojtal[i]
        d_ll = dist_lower_lake[i]
        d_sl = dist_shahpura[i]
        
        # Closest category
        if d_b < 0.03:
            lake_proximity.append("NEAR BHOJTAL")
        elif d_ll < 0.015:
            lake_proximity.append("NEAR LOWER LAKE")
        elif d_sl < 0.02:
            lake_proximity.append("NEAR SHAHPURA LAKE")
        elif lat[i] < 23.18 or lon[i] > 77.48:
            lake_proximity.append("SUBURBAN")
        else:
            lake_proximity.append("INLAND")
            
    lake_proximity = np.array(lake_proximity)
    
    # 3. Features generation
    # housing_median_age (1 to 52 years)
    housing_median_age = np.random.randint(1, 53, size=num_samples).astype(float)
    
    # Households: lognormal distribution (mean ~500)
    households = np.random.lognormal(mean=5.9, sigma=0.6, size=num_samples).astype(int)
    households = np.clip(households, 10, 5000)
    
    # Total rooms: proportional to households, average 5 rooms per household
    rooms_per_household = np.random.normal(5.2, 1.2, num_samples)
    rooms_per_household = np.clip(rooms_per_household, 2.0, 12.0)
    total_rooms = (households * rooms_per_household).astype(int)
    
    # Total bedrooms: proportional to total_rooms, average 0.22 bedrooms per room
    bedrooms_per_room = np.random.normal(0.22, 0.03, num_samples)
    bedrooms_per_room = np.clip(bedrooms_per_room, 0.1, 0.5)
    total_bedrooms = (total_rooms * bedrooms_per_room).astype(float)
    
    # Introduce some missing values (NaN) in total_bedrooms (~1.5%)
    missing_indices = np.random.choice(num_samples, int(num_samples * 0.015), replace=False)
    total_bedrooms[missing_indices] = np.nan
    
    # Population: proportional to households, average 3.5 people per household
    pop_per_household = np.random.normal(3.8, 0.8, num_samples)
    pop_per_household = np.clip(pop_per_household, 1.0, 8.0)
    population = (households * pop_per_household).astype(int)
    
    # Median income (in Lakhs per year): range 1.5 to 30.0, skewed distribution
    median_income = np.random.lognormal(mean=1.9, sigma=0.5, size=num_samples)
    median_income = np.clip(median_income, 1.5, 30.0)
    
    # Convert total_bedrooms to int where not nan
    # We keep floats for total_bedrooms since California dataset uses float (due to missing values/imputers)
    
    # 4. Target Median House Value (in Lakhs INR)
    # Price is a function of income, location premium, households, and age
    
    # Base price
    base_price = 12.0 # Lakhs
    
    # Income effect: highly positive
    income_effect = median_income * 8.5
    
    # Geographic location effects:
    # Closer to Arera colony (premium center) -> higher price
    arera_premium = np.clip(35.0 * (1.0 - (dist_arera / 0.15)), 0.0, 35.0)
    
    # Distance to lakes premiums
    lake_premium_mult = np.ones(num_samples)
    for i in range(num_samples):
        prox = lake_proximity[i]
        if prox == "NEAR BHOJTAL":
            lake_premium_mult[i] = 1.75
        elif prox == "NEAR SHAHPURA LAKE":
            lake_premium_mult[i] = 1.60
        elif prox == "NEAR LOWER LAKE":
            lake_premium_mult[i] = 1.45
        elif prox == "SUBURBAN":
            lake_premium_mult[i] = 0.70
        else:
            lake_premium_mult[i] = 1.00
            
    # Outskirts discount
    outskirts_discount = np.clip(25.0 * (1.0 - (dist_karond / 0.1)), 0.0, 25.0)
    
    # Compute median house value (Lakhs)
    median_house_value = (base_price + income_effect + arera_premium - outskirts_discount) * lake_premium_mult
    
    # Add room size bonus and age effect
    median_house_value += (rooms_per_household - 5.0) * 4.0
    median_house_value -= (housing_median_age - 15.0) * 0.15 # slight discount for old age
    
    # Add random noise
    noise = np.random.normal(0.0, 10.0, num_samples)
    median_house_value += noise
    
    # Minimum house value cap (e.g., 8 Lakhs) and maximum cap (e.g., 250 Lakhs)
    # Just like California dataset is capped at 500,001, we cap Bhopal houses at 250 Lakhs (2.5 Crore INR)
    median_house_value = np.clip(median_house_value, 8.0, 250.0)
    
    # Rounding values for clean display
    median_house_value = np.round(median_house_value, 2)
    
    # 5. Build DataFrame
    df = pd.DataFrame({
        'longitude': np.round(lon, 4),
        'latitude': np.round(lat, 4),
        'housing_median_age': housing_median_age.astype(int),
        'total_rooms': total_rooms,
        'total_bedrooms': total_bedrooms,
        'population': population,
        'households': households,
        'median_income': np.round(median_income, 4),
        'median_house_value': median_house_value,
        'lake_proximity': lake_proximity
    })
    
    # Write to CSV
    df.to_csv(output_file, index=False)
    print(f"Generated Bhopal housing dataset: {num_samples} samples saved to {output_file}")
    print(df.head())

if __name__ == "__main__":
    generate_data()
