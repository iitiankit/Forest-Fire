from flask import Flask, request, render_template
import pickle
import numpy as np

application = Flask(__name__)
app = application

ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
scaler_model = pickle.load(open('models/scaler.pkl', 'rb'))


@app.route("/")
def indexing():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        features = [float(x) for x in request.form.values()]
        scaled_data = scaler_model.transform([features])
        prediction = ridge_model.predict(scaled_data)[0]

        return render_template(
            "index.html",
            prediction_text=f" Predicted FWI: {prediction:.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)

