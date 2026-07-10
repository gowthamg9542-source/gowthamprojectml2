import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent


def load_artifacts():
    with open(BASE_DIR / "fitness_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(BASE_DIR / "scaler.pkl", "rb") as f:
        scaler_payload = pickle.load(f)
    with open(BASE_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return model, scaler_payload, label_encoder


model, scaler_payload, label_encoder = load_artifacts()
scaler = scaler_payload["scaler"]
feature_columns = scaler_payload["feature_columns"]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        exercise_type = request.form.get("exercise_type", "Unknown")
        equipment = request.form.get("equipment", "Unknown")
        level = request.form.get("level", "Unknown")
        rating = float(request.form.get("rating", 0.0) or 0.0)

        input_df = pd.DataFrame(
            [{
                "Type": exercise_type,
                "Equipment": equipment,
                "Level": level,
                "Rating": rating,
            }]
        )

        encoded = pd.get_dummies(input_df[["Type", "Equipment", "Level", "Rating"]], columns=["Type", "Equipment", "Level"])
        for col in feature_columns:
            if col not in encoded.columns:
                encoded[col] = 0
        encoded = encoded[feature_columns]
        encoded["Rating"] = scaler.transform(encoded[["Rating"]])

        pred = model.predict(encoded)[0]
        prediction = label_encoder.inverse_transform([pred])[0]

    return render_template(
        "index.html",
        prediction=prediction,
        exercise_type=exercise_type if "exercise_type" in locals() else None,
        equipment=equipment if "equipment" in locals() else None,
        level=level if "level" in locals() else None,
        rating=rating if "rating" in locals() else None,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
