import numpy as np
from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

import os

# Obtiene la carpeta donde está ubicado app.py (web-app/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Apunta al archivo ufo-model.pkl en la carpeta superior (1-Web-App/)
MODEL_PATH = os.path.join(BASE_DIR, "..", "ufo-model.pkl")

model = pickle.load(open(MODEL_PATH, "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    int_features = [int(x) for x in request.form.values()]
    final_features = [np.array(int_features)]
    prediction = model.predict(final_features)

    output = prediction[0]

    countries = ["Australia", "Canada", "Germany", "UK", "US"]

    return render_template(
        "index.html", prediction_text="Likely country: {}".format(countries[output])
    )


if __name__ == "__main__":
    app.run(debug=True)