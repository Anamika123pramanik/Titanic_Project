#Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import pickle

# Load Dataset
df = pd.read_csv("train.csv")

print(df.head())

#Understand Dataset
print(df.shape)
print(df.columns)
print(df.info())
print(df.isnull().sum())

#Data Cleaning
print("\nOriginal Columns:")
print(df.columns)

df = df.drop(['PassengerId', 'Name', 'Cabin', 'Ticket'], axis=1)


#Handle Missing Values
df['Age'] = df['Age'].fillna(df['Age'].mean())

df['Fare'] = df['Fare'].fillna(df['Fare'].mean())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

#Encoding
df['Sex'] = df['Sex'].map({
    'male': 0,
    'female': 1
})

#Embarked Encoding
df = pd.get_dummies(df, columns=['Embarked'])

#Feature Selection
#Split X and y
X = df.drop('Survived', axis=1)
y = df['Survived']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X.columns)


print(df.shape)
print(df.head())

# MODEL SELECTION
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# MODEL TRAINING
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

pickle.dump(model, open("titanic_model.pkl", "wb"))

# Save Model
pickle.dump(model, open("titanic_model.pkl", "wb"))

print("Model Saved Successfully")


