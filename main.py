# Train a model that classifies as healty and unhealty on the basis of data provided of a person

# Importing libraries 

import numpy as np 
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# Loading the dataset 

df = pd.read_csv("novagen_dataset.csv")

# Splitting the features 

X = df.drop("Target", axis = 1)
y = df["Target"]

# Splitting data into training and testing 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 42, stratify = y
)

# Training the model 

rf = RandomForestClassifier(
    n_estimators = 200, 
    max_depth = None,
    random_state = 42
)

rf.fit(X_train, y_train)

# Printing and predicting the predictions of the model 

y_pred = rf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

