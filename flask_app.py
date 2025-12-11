from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("trained_model.pkl", "rb"))

# Normalization ranges (same used during dataset creation)
ranges = {
    "N": (0, 140),
    "P": (5, 145),
    "K": (5, 205),
    "temperature": (8, 45),
    "humidity": (14, 100),
    "ph": (3, 10),
    "rainfall": (20, 300)
}

def normalize(value, min_val, max_val):
    return (value - min_val) / (max_val - min_val)


@app.route('/')
def home():
    return render_template("crop.html")


@app.route('/predict', methods=['POST'])
def predict():
    try:
        raw = request.form

        # Normalize input exactly like training data
        N = normalize(float(raw['N']), *ranges["N"])
        P = normalize(float(raw['P']), *ranges["P"])
        K = normalize(float(raw['K']), *ranges["K"])
        temperature = normalize(float(raw['temperature']), *ranges["temperature"])
        humidity = normalize(float(raw['humidity']), *ranges["humidity"])
        ph = normalize(float(raw['ph']), *ranges["ph"])
        rainfall = normalize(float(raw['rainfall']), *ranges["rainfall"])

        final_input = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        prediction = model.predict(final_input)[0]

        return render_template("result.html", crop_name=prediction)

    except Exception as e:
        return render_template("result.html", crop_name=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
