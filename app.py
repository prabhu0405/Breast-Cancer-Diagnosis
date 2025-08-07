from flask import Flask, request, jsonify
import numpy as np
import joblib

app = Flask(__name__)

# Load your trained model
model = joblib.load('breast_cancer_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    try:
        # Extract the 10 prediction variables from the JSON
        features = [
            data['radius_mean'],
            data['texture_mean'],
            data['perimeter_mean'],
            data['area_mean'],
            data['smoothness_mean'],
            data['compactness_mean'],
            data['concavity_mean'],
            data['concave_points_mean'],
            data['symmetry_mean'],
            data['fractal_dimension_mean']
        ]

        # Convert to numpy array and predict
        input_data = np.array(features).reshape(1, -1)
        prediction = model.predict(input_data)[0]

        result = 'Malignant' if prediction == 1 else 'Benign'

        return jsonify({'prediction': result})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
