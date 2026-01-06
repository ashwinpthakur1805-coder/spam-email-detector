
import pickle

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

msg = input("Enter message: ")
vec = vectorizer.transform([msg])
pred = model.predict(vec)[0]

print("SPAM" if pred == "spam" else "HAM")
