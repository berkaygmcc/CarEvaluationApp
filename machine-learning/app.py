import pandas as pd
import joblib
from flask import Flask, request, jsonify

app = Flask(__name__)

decision_tree = joblib.load("models/decision_tree.pkl")
random_forest = joblib.load("models/random_forest.pkl")
knn = joblib.load("models/knn.pkl")

features = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety"
    ]

allowed_values = {
    "buying": ["vhigh", "high", "med", "low"],
    "maint": ["vhigh", "high", "med", "low"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"]
    }

@app.route("/predict", methods=["POST"])
def predict():

    input_data = request.get_json(silent=True)

    if not isinstance(input_data, dict):
        return jsonify({"error": "Invalid or missing JSON payload"}), 400

    for feature in features:
        if feature not in input_data:
            return jsonify({"error": feature + " is missing"}), 400

        if input_data[feature] not in allowed_values[feature]:
            return jsonify({"error": "Invalid value for " + feature}), 400

    input_df = pd.DataFrame([input_data], columns=features)

    decision_tree_prediction = decision_tree.predict(input_df)[0]
    random_forest_prediction = random_forest.predict(input_df)[0]
    knn_prediction = knn.predict(input_df)[0]

    resulst = {
        "decision_tree": str(decision_tree_prediction),
        "random_forest": str(random_forest_prediction),
        "knn": str(knn_prediction)
    }

    return jsonify(resulst)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)