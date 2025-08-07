from flask import Flask, request, jsonify
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('breast_cancer_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if request.content_type.startswith('application/json'):
            data = request.get_json()
        elif request.content_type.startswith('multipart/form-data'):
            data = request.form
        else:
            return jsonify({'error': 'Unsupported content type'}), 400

        features = [
            float(data['radius_mean']),
            float(data['texture_mean']),
            float(data['perimeter_mean']),
            float(data['area_mean']),
            float(data['smoothness_mean']),
            float(data['compactness_mean']),
            float(data['concavity_mean']),
            float(data['concave_points_mean']),
            float(data['symmetry_mean']),
            float(data['fractal_dimension_mean'])
        ]


        input_data = np.array(features).reshape(1, -1)
        prediction = model.predict(input_data)[0]

        result = 'Malignant' if prediction == 1 else 'Benign'

        return jsonify({'prediction': result})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run()
