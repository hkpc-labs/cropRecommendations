# app.py

import pandas as pd
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS # To handle cross-origin requests
from scipy.spatial import distance

# --- 1. INITIALIZE THE FLASK APP ---
app = Flask(__name__)
CORS(app) # This is crucial to allow your web page to talk to this API

# --- 2. LOAD THE SAVED MODEL AND DATA ---
try:
    model = joblib.load('crop_model.pkl')
    recommender_data = pd.read_csv('crop_data_for_recommender.csv')
    print("✅ Model and data loaded successfully")
except Exception as e:
    print(f"❌ Error loading model or data: {e}")
    model = None
    recommender_data = None

# --- 3. DEFINE THE RECOMMENDER FUNCTION ---
def recommendor(user_input_list, data, predicted_crop, no_of_recomm=5):
    distances = []
    # Use only climate features for recommendation
    climate_features = ['temperature', 'humidity', 'rainfall']
    
    for index, row in data.iterrows():
        current_climate = row[climate_features].tolist()
        d = distance.euclidean(user_input_list, current_climate)
        distances.append((d, row['label']))
        
    distances.sort()
    
    recomm = []
    seen_crops = {predicted_crop} # Start by excluding the predicted crop
    
    for d, crop in distances:
        if crop not in seen_crops:
            recomm.append(crop)
            seen_crops.add(crop)
        if len(recomm) >= no_of_recomm:
            break
            
    return recomm

# --- 4. DEFINE THE PREDICTION API ENDPOINT ---
@app.route('/predict', methods=['POST'])
def predict():
    if not model or recommender_data is None:
        return jsonify({'error': 'Model not loaded correctly'}), 500

    try:
        # Get data from the POST request
        data = request.get_json()
        print(f"Received data: {data}")

        # Ensure all required fields are present
        required_fields = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        if not all(field in data for field in required_fields):
            return jsonify({'error': 'Missing required fields'}), 400

        # Create a list in the correct order for the model
        input_data = [
            float(data['N']), float(data['P']), float(data['K']),
            float(data['temperature']), float(data['humidity']),
            float(data['ph']), float(data['rainfall'])
        ]

        # Make prediction
        pred = model.predict([input_data])
        predicted_crop = pred[0]
        
        # Get recommendations
        user_climate = [float(data['temperature']), float(data['humidity']), float(data['rainfall'])]
        recommendations = recommendor(user_climate, recommender_data, predicted_crop)

        # Return the response as JSON
        response = {
            'predictedCrop': predicted_crop,
            'recommendations': recommendations
        }
        return jsonify(response)

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return jsonify({'error': 'An error occurred during prediction.'}), 500

# --- 5. RUN THE APP ---
if __name__ == '__main__':
    # For local testing, you can run this file.
    # For deployment, a WSGI server like Gunicorn will be used.
    app.run(debug=True, port=5000)