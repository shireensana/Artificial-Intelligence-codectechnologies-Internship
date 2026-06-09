import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("NEW VERSION RUNNING")

print("\nLoading dataset...")

data = pd.read_csv("spam.csv")

print("\nRows in Dataset:", len(data))

print("\nLabel Distribution:")
print(data["label"].value_counts())

print("\nDataset Loaded Successfully!")
print("\nFirst 5 Records:")
print(data.head())

emails = data["email"].astype(str)
labels = data["label"]

emails = emails.str.lower()

print("\nPreparing text data...")

vectorizer = TfidfVectorizer(stop_words="english")

X = vectorizer.fit_transform(emails)
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Model...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\n===================================")
print(" Spam Email Classifier ")
print("===================================")

while True:

    user_input = input("\nEnter an email message (type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("\nProgram Closed Successfully.")
        break

    processed_text = vectorizer.transform([user_input.lower()])

    prediction = model.predict(processed_text)

    probabilities = model.predict_proba(processed_text)

    confidence = max(probabilities[0]) * 100

    print("Prediction:", prediction[0])
    print("Confidence:", round(confidence, 2), "%")
    