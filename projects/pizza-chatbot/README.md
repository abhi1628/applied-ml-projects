# Pizza Shop Chatbot

An intent-matching chatbot for a pizza shop using bag-of-words features and multinomial Naive Bayes.

- Bot and command-line interface: [chatbot.py](chatbot.py)
- Walkthrough and failure analysis: [pizza_chatbot.ipynb](pizza_chatbot.ipynb)

## How it works

Fifteen intents (greeting, menu, delivery, offers, payment, opening hours, ...) each have three example phrasings and three replies. `CountVectorizer` (words and word pairs) turns each phrasing into counts and Naive Bayes learns which words belong to which intent. A message is answered with a random reply from the most likely intent. If the message contains no known words or the top probability is below 0.30, the bot asks the user to rephrase instead of guessing.

## Results

In-scope questions such as "what pizzas do you have" or "any discounts today?" are matched with probability above 0.8; one-word greetings such as "hi" and "bye" score just above 0.5. Out-of-scope input ("what's the weather like", "asdfgh") gets the fallback. Paraphrases are the weakness: "can I get it delivered to my house?" is confidently sent to the customisation intent because it shares "can I", since Naive Bayes only sees exact word overlap. The notebook lists these cases.

## Run

```
python chatbot.py
```

## Changes from the first version

The first version trained on one document per intent and had no fallback, so any input, including gibberish, got a confident answer. It also ran an `input()` loop inside the notebook. Training now uses each phrasing separately, low-confidence messages fall back, and the interactive loop lives in `chatbot.py`.
