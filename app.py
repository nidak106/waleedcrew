from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the model when the application starts
model_path = os.path.join(os.path.dirname(__file__), 'model/diabetes_model.pkl')
model = joblib.load(model_path)

@app.route('/predict', methods=['POST'])
def predict():
    # Expect JSON payload with required features
    data = request.get_json()
    # Features in expected order
    expected_features = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ]

    # Validate input
    if not data:
        return jsonify({'error': 'No input data provided'}), 400

    # Convert to DataFrame
    try:
        # ensure the data is a list of records or a single dict
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)

        # Keep only expected features and order them
        df = df[expected_features]
    except Exception as e:
        return jsonify({'error': f'Invalid input format: {str(e)}'}), 400

    # Make prediction
    try:
        prediction = model.predict(df)
    except Exception as e:
        return jsonify({'error': f'Model prediction error: {str(e)}'}), 500

    # Return first prediction (assuming single input)
    result = int(prediction[0]) if len(prediction) > 0 else None
    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)
