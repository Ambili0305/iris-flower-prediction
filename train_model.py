from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import json
import numpy as np

iris = load_iris()
X = iris.data
y = iris.target
class_names = iris.target_names.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

joblib.dump(model, "iris_model.pkl")

metadata = {"class_names": class_names, "feature_names": iris.feature_names}
with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

with open("metrics.txt", "w") as f:
    f.write(f"Train accuracy: {train_acc:.4f}\n")
    f.write(f"Test accuracy: {test_acc:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_test_pred, target_names=class_names))

print("Training complete!")
