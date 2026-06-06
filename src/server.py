import http.server
import json
import os
import urllib.parse
import pandas as pd
import numpy as np
from src.model import load_artifacts

# Global references for model and pipeline
model = None
pipeline = None

# Asset directory calculations
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "web"))
DATA_FILE = os.path.abspath(os.path.join(CURRENT_DIR, "..", "bhopal_housing.csv"))

class BhopalHousingHTTPRequestHandler(http.server.BaseHTTPRequestHandler):
    
    def log_message(self, format, *args):
        # Clean logging output
        print(f"[HTTP Server] {format % args}")
        
    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        
        # Static website serving
        if path == "/" or path == "/index.html":
            self.serve_file(os.path.join(WEB_DIR, "index.html"), "text/html")
        elif path == "/style.css":
            self.serve_file(os.path.join(WEB_DIR, "style.css"), "text/css")
        elif path == "/script.js":
            self.serve_file(os.path.join(WEB_DIR, "script.js"), "application/javascript")
        elif path == "/api/metadata":
            self.handle_metadata()
        else:
            self.send_error(404, f"File not found: {path}")
            
    def do_POST(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        
        if path == "/api/predict":
            self.handle_predict()
        elif path == "/api/predict_batch":
            self.handle_predict_batch()
        else:
            self.send_error_json(404, f"Endpoint not found: {path}")
            
    def serve_file(self, filepath, content_type):
        if not os.path.exists(filepath):
            self.send_error(404, f"File {os.path.basename(filepath)} not found.")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with open(filepath, "rb") as f:
            self.wfile.write(f.read())
            
    def handle_metadata(self):
        global model, pipeline
        try:
            # Try to extract actual feature importances if model is loaded
            feature_importances = None
            if model is not None and hasattr(model, "feature_importances_"):
                try:
                    num_cols = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 
                                'population', 'households', 'median_income', 'rooms_per_household', 
                                'population_per_household', 'bedrooms_per_room']
                    # Retrieve OHE category names from column transformer
                    cat_pipeline = pipeline.transformers_[1][1]
                    onehot = cat_pipeline.named_steps['onehot']
                    cat_categories = [f"lake_{c}" for c in onehot.categories_[0]]
                    feature_names = num_cols + cat_categories
                    
                    importances = model.feature_importances_
                    feature_importances = {name: float(imp) for name, imp in zip(feature_names, importances)}
                except Exception as ex:
                    print(f"Error extracting feature importances: {ex}")

            if os.path.exists(DATA_FILE):
                df = pd.read_csv(DATA_FILE)
                metadata = {
                    "longitude": {"min": float(df["longitude"].min()), "max": float(df["longitude"].max())},
                    "latitude": {"min": float(df["latitude"].min()), "max": float(df["latitude"].max())},
                    "housing_median_age": {"min": float(df["housing_median_age"].min()), "max": float(df["housing_median_age"].max())},
                    "total_rooms": {"min": float(df["total_rooms"].min()), "max": float(df["total_rooms"].max())},
                    "total_bedrooms": {"min": float(df["total_bedrooms"].min()), "max": float(df["total_bedrooms"].max())},
                    "population": {"min": float(df["population"].min()), "max": float(df["population"].max())},
                    "households": {"min": float(df["households"].min()), "max": float(df["households"].max())},
                    "median_income": {"min": float(df["median_income"].min()), "max": float(df["median_income"].max())},
                    "lake_proximity": sorted(list(df["lake_proximity"].unique())),
                    "sample_size": len(df),
                    "feature_importances": feature_importances
                }
            else:
                # Default fallbacks if file not generated yet
                metadata = {
                    "longitude": {"min": 77.30, "max": 77.52},
                    "latitude": {"min": 23.15, "max": 23.32},
                    "housing_median_age": {"min": 1, "max": 52},
                    "total_rooms": {"min": 100, "max": 10000},
                    "total_bedrooms": {"min": 20, "max": 2500},
                    "population": {"min": 50, "max": 15000},
                    "households": {"min": 10, "max": 5000},
                    "median_income": {"min": 1.5, "max": 30.0},
                    "lake_proximity": ["INLAND", "NEAR BHOJTAL", "NEAR LOWER LAKE", "NEAR SHAHPURA LAKE", "SUBURBAN"],
                    "sample_size": 0,
                    "feature_importances": feature_importances
                }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(metadata).encode("utf-8"))
        except Exception as e:
            self.send_error_json(500, f"Error generating metadata: {str(e)}")
            
    def handle_predict(self):
        global model, pipeline
        if model is None or pipeline is None:
            self.send_error_json(503, "Prediction model is not loaded. Please train the model first.")
            return
            
        try:
            content_length = int(self.headers["Content-Length"])
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)
            
            # Format features in exact expected order
            features = [
                'longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 
                'population', 'households', 'median_income', 'lake_proximity'
            ]
            
            df_input = pd.DataFrame([data])
            df_input = df_input[features]
            
            # Perform prediction
            transformed = pipeline.transform(df_input)
            prediction = model.predict(transformed)[0]
            
            response = {"predicted_price": float(np.round(prediction, 2))}
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        except Exception as e:
            self.send_error_json(500, f"Prediction error: {str(e)}")
            
    def handle_predict_batch(self):
        global model, pipeline
        if model is None or pipeline is None:
            self.send_error_json(503, "Prediction model is not loaded. Please train the model first.")
            return
            
        try:
            content_length = int(self.headers["Content-Length"])
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)
            
            if not isinstance(data, list):
                self.send_error_json(400, "Request body must be a list of house feature objects.")
                return
                
            features = [
                'longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 
                'population', 'households', 'median_income', 'lake_proximity'
            ]
            
            df_input = pd.DataFrame(data)
            
            # Ensure all features exist
            for col in features:
                if col not in df_input.columns:
                    # Provide defaults for non-critical inputs, raise error for critical ones
                    if col in ['longitude', 'latitude', 'median_income', 'lake_proximity']:
                        self.send_error_json(400, f"Missing required column in batch input: {col}")
                        return
                    else:
                        df_input[col] = np.nan # simple imputer will handle numerical ones
                        
            df_input = df_input[features]
            
            transformed = pipeline.transform(df_input)
            predictions = model.predict(transformed)
            
            response = {
                "predictions": [float(np.round(p, 2)) for p in predictions]
            }
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        except Exception as e:
            self.send_error_json(500, f"Batch prediction error: {str(e)}")
            
    def send_error_json(self, status_code, message):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"error": message}).encode("utf-8"))

def start_server(port=8000, model_file="model.pkl", pipeline_file="pipeline.pkl"):
    global model, pipeline
    try:
        model, pipeline = load_artifacts(model_file, pipeline_file)
        print("Model and pipeline loaded successfully.")
    except Exception as e:
        print(f"Warning: Model could not be loaded: {e}")
        print("Run with --train first to generate the models, or serving API predictions will fail.")
        
    server_address = ("", port)
    httpd = http.server.HTTPServer(server_address, BhopalHousingHTTPRequestHandler)
    print(f"Bhopal Housing dashboard active at: http://localhost:{port}")
    print("Press Ctrl+C to stop the server.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()
        print("Server stopped.")
