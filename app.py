from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load pipeline model
model = joblib.load("income_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        data = {
            "age": int(request.form["age"]),
            "workclass": request.form["workclass"],
            "education": request.form["education"],
            "marital-status": request.form["marital_status"],
            "occupation": request.form["occupation"],
            "relationship": request.form["relationship"],
            "race": request.form["race"],
            "gender": request.form["sex"],
            "capital-gain": int(request.form["capital_gain"]),
            "capital-loss": int(request.form["capital_loss"]),
            "hours-per-week": int(request.form["hours"]),
            "native-country": request.form["country"]
        }

        df = pd.DataFrame([data])
        result = model.predict(df)[0]

        prediction = (
                "Income is above 50K"
                if result == 1
                else "Income is below 50K"
                )


    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
