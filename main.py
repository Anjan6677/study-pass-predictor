"""Study Pass Predictor - Lesson 25-এর পরের ছোট project.
Data: পড়ার ঘণ্টা + আগের marks -> pass(1)/fail(0)
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# প্রতিটা row: [পড়ার ঘণ্টা, আগের marks]
X = np.array([
    [1.0, 35], [1.5, 42], [2.0, 45], [2.5, 52], [3.0, 58],
    [3.5, 63], [4.0, 70], [4.5, 74], [5.0, 82], [6.0, 90],
    [2.2, 48], [3.2, 60], [4.2, 72], [5.5, 86], [1.8, 40],
])
y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Test predictions:", predictions)
print("Actual:          ", y_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion matrix:\n", confusion_matrix(y_test, predictions))

# নিজের মান বসিয়ে দেখো: [ঘণ্টা, আগের marks]
me = np.array([[4.0, 65]])
print("আমার prediction (1=pass, 0=fail):", model.predict(me)[0])
