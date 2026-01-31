import nltk
import string
import numpy as np

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_faqs(filename):
    questions = []
    answers = []

    with open(filename, "r", encoding="utf-8") as file:
        lines = file.read().split("\n")

    i = 0
    while i < len(lines):
        if lines[i].strip() != "":
            questions.append(lines[i])
            answers.append(lines[i + 1])
            i += 3
        else:
            i += 1

    return questions, answers


def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word not in string.punctuation]

    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]

    return " ".join(tokens)


def chatbot_response(user_input, questions, answers, vectorizer, tfidf_matrix):
    user_input = preprocess(user_input)
    user_vector = vectorizer.transform([user_input])

    similarity = cosine_similarity(user_vector, tfidf_matrix)
    best_match_index = similarity.argmax()
    best_score = similarity[0][best_match_index]

    if best_score < 0.2:
        return "Sorry, I don't understand your question 😕"
    else:
        return answers[best_match_index]


def main():
    print("🤖 FAQ Chatbot (type 'exit' to quit)\n")

    questions, answers = load_faqs("faqs.txt")
    processed_questions = [preprocess(q) for q in questions]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(processed_questions)

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Chatbot: Goodbye 👋")
            break

        # Greeting
        if user_input.lower() in ["hi", "hello", "hey"]:
            print("Chatbot: Hello! Ask me something related to Python or ML 😊")
            continue

        # How are you
        if user_input.lower() in [
            "how are you",
            "how r u",
            "how are you doing",
            "how do you do"
        ]:
            print("Chatbot: I'm doing great! 😊 How can I help you today?")
            continue

        # FAQ response
        response = chatbot_response(
            user_input, questions, answers, vectorizer, tfidf_matrix
        )
        print("Chatbot:", response)


if __name__ == "__main__":
    main()
