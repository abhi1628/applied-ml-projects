"""Intent-matching chatbot for a pizza shop.

Each user message is turned into word counts (bag of words) and a multinomial
Naive Bayes classifier picks the closest intent. A random response for that
intent is returned. If the message shares no vocabulary with the training
patterns, or the classifier is not confident, the bot says so instead of
guessing.

Run interactively:
    python chatbot.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

INTENTS = {
    "greeting": {
        "patterns": ["hello", "hi", "hey"],
        "responses": [
            "Hi! Welcome to Pizza Delight. How can I help you today?",
            "Hello! Craving some pizza?",
            "Hey there! Ready to order your favorite pizza?",
        ],
    },
    "wellbeing": {
        "patterns": ["how are you", "how's it going", "how do you do"],
        "responses": [
            "I'm great! Always happy to talk about pizza!",
            "I'm doing cheesy good! How about you?",
            "Feeling saucy! What pizza can I get for you?",
        ],
    },
    "identity": {
        "patterns": ["what is your name", "who are you", "what should I call you"],
        "responses": [
            "I'm PizzaBot, your pizza ordering assistant!",
            "You can call me PizzaBot!",
            "I'm Pizza Delight's virtual assistant.",
        ],
    },
    "goodbye": {
        "patterns": ["bye", "goodbye", "see you later"],
        "responses": [
            "Goodbye! Hope to serve you a delicious pizza soon!",
            "See you next time! Enjoy your meal!",
            "Bye! Don't forget to try our new flavors next time!",
        ],
    },
    "menu": {
        "patterns": ["what pizzas do you have", "menu", "available pizzas"],
        "responses": [
            "We have Margherita, Pepperoni, BBQ Chicken, Veggie Supreme, and more! Check our menu for details.",
            "Our top pizzas include Cheese Burst, Paneer Tikka, and Pepperoni. What would you like?",
            "We offer a variety of pizzas! Visit our website for the full menu.",
        ],
    },
    "how_to_order": {
        "patterns": ["how to order a pizza", "how can I buy a pizza", "how do I place an order"],
        "responses": [
            "You can order online, call us, or visit our nearest outlet!",
            "Go to our website, select your pizza, and place the order easily!",
            "Just tell me what you'd like, and I can guide you through the ordering process!",
        ],
    },
    "opening_hours": {
        "patterns": ["what are your store timings", "what time do you open", "working hours"],
        "responses": [
            "We are open from 10 AM to 11 PM every day!",
            "Our store operates from 10 AM to 11 PM. Late-night cravings? We’ve got you!",
            "We serve delicious pizzas from 10 AM to 11 PM. Drop by anytime!",
        ],
    },
    "delivery": {
        "patterns": ["do you offer home delivery", "can you deliver pizza", "is delivery available"],
        "responses": [
            "Yes, we offer home delivery! Just order online or call us.",
            "Absolutely! We deliver fresh pizzas right to your doorstep.",
            "Yes, we deliver! Place your order on our app or website!",
        ],
    },
    "vegetarian": {
        "patterns": ["do you have vegetarian options", "veg pizzas", "non-meat pizzas"],
        "responses": [
            "Yes! We have Margherita, Veggie Supreme, Farmhouse, and more.",
            "Of course! Our menu has plenty of delicious vegetarian pizzas.",
            "Yes, we offer a variety of vegetarian pizzas! Check out our menu.",
        ],
    },
    "offers": {
        "patterns": ["what are your offers today", "any discounts", "deals available"],
        "responses": [
            "Today's offer: Buy 1 Get 1 Free on all medium pizzas!",
            "We have 20% off on orders above $15!",
            "Check our website for the latest discounts and offers!",
        ],
    },
    "delivery_time": {
        "patterns": ["how long does delivery take", "when will my order arrive", "delivery time"],
        "responses": [
            "Our delivery usually takes 30-45 minutes, depending on location.",
            "We deliver within 30 minutes for nearby areas!",
            "Your pizza will arrive hot and fresh within 30-45 minutes!",
        ],
    },
    "customisation": {
        "patterns": ["can I customize my pizza", "can I choose toppings", "make my own pizza"],
        "responses": [
            "Yes! You can add extra cheese, toppings, and even choose your crust!",
            "Absolutely! Choose your base, sauce, and toppings for a custom pizza.",
            "Yes! We let you create your dream pizza with our customization options!",
        ],
    },
    "gluten_free": {
        "patterns": ["do you have gluten-free pizza", "gluten-free options", "no gluten pizzas"],
        "responses": [
            "Yes! We offer gluten-free crust options on select pizzas.",
            "Absolutely! Ask for our gluten-free pizza options when you order.",
            "Yes, we provide gluten-free pizzas! Check our special menu.",
        ],
    },
    "payment": {
        "patterns": ["can I pay online", "payment methods", "do you accept cards"],
        "responses": [
            "Yes, we accept online payments via credit card, UPI, and digital wallets.",
            "Of course! You can pay online securely when placing your order.",
            "Yes! We accept online payments through multiple methods.",
        ],
    },
    "support": {
        "patterns": ["how to contact customer support", "help center", "customer service"],
        "responses": [
            "You can call our helpline at 123-456-7890 or chat with us online.",
            "Our support team is available via phone, chat, and email!",
            "Reach us through our website or call 123-456-7890 for support.",
        ],
    },
}

FALLBACK = "Sorry, I didn't catch that. You can ask about the menu, delivery, offers, timings or payment."


@dataclass
class Reply:
    intent: str | None
    confidence: float
    text: str


class PizzaBot:
    def __init__(self, intents: dict = INTENTS, min_confidence: float = 0.3, seed: int | None = None):
        self.intents = intents
        self.min_confidence = min_confidence
        self.rng = random.Random(seed)
        patterns, labels = [], []
        for name, spec in intents.items():
            for pattern in spec["patterns"]:
                patterns.append(pattern)
                labels.append(name)
        # token_pattern keeps one-letter words such as "I"; bigrams help with "how are" vs "how to"
        self.vectorizer = CountVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        self.model = MultinomialNB(alpha=0.1)
        self.model.fit(self.vectorizer.fit_transform(patterns), labels)

    def classify(self, message: str) -> tuple[str | None, float]:
        vec = self.vectorizer.transform([message.lower()])
        if vec.nnz == 0:
            return None, 0.0
        proba = self.model.predict_proba(vec)[0]
        best = proba.argmax()
        return self.model.classes_[best], float(proba[best])

    def reply(self, message: str) -> Reply:
        intent, confidence = self.classify(message)
        if intent is None or confidence < self.min_confidence:
            return Reply(None, confidence, FALLBACK)
        return Reply(intent, confidence, self.rng.choice(self.intents[intent]["responses"]))


def main() -> None:
    bot = PizzaBot()
    print("PizzaBot: Hello! Type 'exit' to stop chatting.")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"exit", "quit"}:
            break
        if message:
            print("PizzaBot:", bot.reply(message).text)
    print("PizzaBot: Goodbye! Enjoy your pizza!")


if __name__ == "__main__":
    main()
