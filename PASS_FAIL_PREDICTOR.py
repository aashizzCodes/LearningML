import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text

hours_attendance = np.array([[1,2], [2,3], [3,4], [5,6], [6,7], [8,10]])
results = np.array([0, 0, 0, 1, 1, 1])

x_train , x_test , y_train , y_test = train_test_split(hours,results, test_size=0.3, random_state=42)

model = DecisionTreeClassifier()

model.fit(x_train,y_train)

pred = model.predict([[4]])
print(export_text(model, feature_names=["hours"]))