import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

try:
    df = pd.read_csv("data/news_data.csv")
except FileNotFoundError:
    print("No data in CSV. Run collect_data.py first.")
    exit()

sentiments = []

for text in df["title"]:
    score = analyzer.polarity_scores(str(text))
    compound = score["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    sentiments.append(label)

df["sentiment"] = sentiments
df.to_csv("data/news_sentiment.csv", index=False)
print("Sentiment analysis complete. Sample:")
print(df.head())