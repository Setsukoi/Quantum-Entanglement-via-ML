from src.dataset import generate_dataset
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

X, y = generate_dataset(5000, 5000)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size = 0.2,
    random_state = 0,
    stratify = y
)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        max_iter=1000,
        random_state=0,
        early_stopping=True
    )
)

model.fit(X_train, y_train)

y_predictions = model.predict(X_test)

print(confusion_matrix(y_test, y_predictions))
print(classification_report(
    y_test,
    y_predictions,
    target_names=["separable", "entangled"]
))

print("Accuracy:", accuracy_score(y_test, y_predictions))
print(classification_report(y_test, y_predictions))