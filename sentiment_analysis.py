import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Loading dataset...")

data = pd.read_csv("tweets.csv")

print("\nDataset Loaded Successfully!")
print("\nFirst 5 Records:")
print(data.head())

tweets = data["tweet"].astype(str)
sentiments = data["sentiment"]

# Convert all text to lowercase
tweets = tweets.str.lower()

print("\nPreparing text data...")

vectorizer = TfidfVectorizer(stop_words="english")

X = vectorizer.fit_transform(tweets)
y = sentiments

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

print("\nTwitter Sentiment Analyzer Started")

while True:

    user_input = input("\nEnter a tweet (type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("\nProgram Closed Successfully")
        break

    processed_text = vectorizer.transform([user_input.lower()])

    prediction = model.predict(processed_text)

    print("Predicted Sentiment:", prediction[0])