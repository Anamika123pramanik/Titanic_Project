import pickle
import pandas as pd

# Load Model
model = pickle.load(open("titanic_model.pkl", "rb"))

# Sample Passenger
sample = pd.DataFrame([[
    3, 0, 22, 1, 0, 7.25, 0, 0, 1
]], columns=[
    'Pclass',
    'Sex',
    'Age',
    'SibSp',
    'Parch',
    'Fare',
    'Embarked_C',
    'Embarked_Q',
    'Embarked_S'
])

# Predict
prediction = model.predict(sample)

print("Prediction:", prediction)

if prediction[0] == 1:
    print("Passenger Survived")
else:
    print("Passenger Did Not Survive")