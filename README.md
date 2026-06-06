# Bhopal Housing Price Prediction Engine (City of Lakes)

This project is a complete, production-ready machine learning system that predicts residential property values in **Bhopal, India** (the "City of Lakes"). It provides custom feature engineering, multi-algorithm training with cross-validation evaluations, a unified CLI, and an interactive, visually stunning local web dashboard.

---

## 🏗️ Project Architecture

The codebase has been refactored from single-file scripts into a clean, modular structure:

```text
Project-Gurgaon/
│
├── src/                          # Modular Python ML Package
│   ├── __init__.py               # Package initialization
│   ├── data.py                   # Data loading, stratified splits, inputs & outputs
│   ├── pipeline.py               # Custom feature adder and Pipeline builder
│   ├── model.py                  # Random Forest training, CV, hyperparameter tuning
│   └── server.py                 # Built-in lightweight HTTP API server
│
├── web/                          # Visual Web Dashboard Assets
│   ├── index.html                # Layout structural template (Leaflet map, Chart.js)
│   ├── style.css                 # Custom glassmorphic dark-theme styles
│   └── script.js                 # API bindings, map marker drag, and charts logic
│
├── tests/                        # Automated unit tests
│   └── test_pipeline.py          # Pre-processing & custom adder unit tests
│
├── main.py                       # Unified Command-Line Interface (CLI) Entrypoint
├── generate_bhopal_data.py       # Bhopal synthetic housing data generator
├── requirements.txt              # Project dependencies list
└── README.md                     # Documentation (this file)
```

---

## 📊 Features & Engineering

To reflect Bhopal's geography (famous for its lake view properties) and local currency formats, the system implements:
1. **Target Metric**: Values are predicted in **Lakhs of Rupees (INR)**.
2. **Lake Proximity** (`lake_proximity`): Replaces California's ocean proximity with proximity categories local to Bhopal lakes:
   - `NEAR BHOJTAL` (Upper Lake - highly premium)
   - `NEAR LOWER LAKE` (Central, premium)
   - `NEAR SHAHPURA LAKE` (Arera Colony area, premium)
   - `INLAND` (Standard city areas)
   - `SUBURBAN` (Outskirts like Kolar/Bairagarh)
3. **Engineered Attributes**:
   - `rooms_per_household` = total rooms / households
   - `population_per_household` = population / households
   - `bedrooms_per_room` = total bedrooms / total rooms

---

## 🚀 Setup & Execution

### 1. Prerequisites & Installation
Ensure you have Python 3.8+ installed. Install the dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. Generate the Dataset
Generate 10,000 synthetic residential records representing Bhopal's coordinates and price distributions:
```bash
python main.py --generate-data
```
*Saves to `bhopal_housing.csv`.*

### 3. Evaluate Algorithms
Compare performance benchmarks (Linear Regression, Decision Tree, Random Forest) via 10-fold cross-validation:
```bash
python main.py --eval
```
Our **Random Forest Regressor** achieves the lowest RMSE of **~11.18 Lakhs INR**.

### 4. Train the Model
Train and save the Random Forest model and preprocessing pipeline:
```bash
python main.py --train
```
*Saves `model.pkl` and `pipeline.pkl`, and extracts a test set to `input.csv`.*

Optional hyperparameter tuning:
```bash
python main.py --train --tune
```

### 5. Run Batch Predictions (CLI)
Predict on a batch file (`input.csv`) and output results:
```bash
python main.py --predict --input input.csv --output output.csv
```

### 6. Start the Web Dashboard
Launch the zero-dependency built-in web server:
```bash
python main.py --serve
```
Access the interactive interface by opening: **[http://localhost:8000](http://localhost:8000)**

---

## 🏡 Interactive Dashboard Features
- **🏡 Single House Prediction**: Set attributes (income, age, size, lake proximity) with sliders, drag the red marker anywhere around Bhopal on the map, and view the price in Lakhs and Crores.
- **📊 Analytics**: Inspect real-time feature importances and ratings tables.
- **📂 Batch Estimation**: Drag and drop a CSV of house records to predict prices, view locations instantly on the map as glowing circle layers (color-coded by valuation tier), and download the completed output CSV.

---

## 🧪 Running Unit Tests
Verify the data transformations and pipeline steps:
```bash
python -m unittest discover -s tests -p "test_*.py"
```
