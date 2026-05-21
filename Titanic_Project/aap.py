from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# ⚠️ Safe model loading
try:
    model = pickle.load(open("titanic_model.pkl", "rb"))
except Exception as e:
    print("Model loading error:", e)
    model = None


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    try:
        Pclass = int(request.form['Pclass'])
        Sex = int(request.form['Sex'])
        Age = float(request.form['Age'])
        SibSp = int(request.form['SibSp'])
        Parch = int(request.form['Parch'])
        Fare = float(request.form['Fare'])
        Embarked = request.form['Embarked']

        # One-hot encoding
        Embarked_C = 1 if Embarked == 'C' else 0
        Embarked_Q = 1 if Embarked == 'Q' else 0
        Embarked_S = 1 if Embarked == 'S' else 0

        data = pd.DataFrame([[
            Pclass, Sex, Age, SibSp, Parch,
            Fare, Embarked_C, Embarked_Q, Embarked_S
        ]], columns=[
            'Pclass', 'Sex', 'Age', 'SibSp',
            'Parch', 'Fare',
            'Embarked_C', 'Embarked_Q', 'Embarked_S'
        ])

        if model is None:
            return render_template("index.html", prediction_text="Model not loaded!")

        prediction = model.predict(data)

        result = "Passenger Survived" if prediction[0] == 1 else "Passenger Did Not Survive"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")


if __name__ == "__main__":
    app.run(debug=True)