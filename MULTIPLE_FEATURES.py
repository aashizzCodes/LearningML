import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text

features = np.array([
    [2, 0],
    [2, 1],
    [5, 0],
    [5, 1],
    [7, 0],
    [7, 1]
])

results = np.array([0, 1, 0, 1, 0, 1])

X , x, Y , y = train_test_split(features,results,test_size=0.3,random_state=42)

model = DecisionTreeClassifier()

model.fit(X,Y)

print(model.predict([[4,0]]))

print(export_text(model, feature_names=["hours","homework"]))