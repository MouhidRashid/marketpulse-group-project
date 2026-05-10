import yfinance as yf
import feedparser
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

os.makedirs("data", exist_ok=True)

# --- 1. Fetch Stock Data (Yahoo Finance with Smart Fallback) ---
print("Fetching Yahoo Finance data...")
try:
    ticker = yf.Ticker("AAPL") 
    df_stock = ticker.history(period="1mo")
    
    # If Yahoo returns empty data, trigger the fallback
    if df_stock.empty:
        raise ValueError("Yahoo Finance returned an empty dataset.")
        
    df_stock.reset_index(inplace=True)
    print(f"✅ Live stock data saved: {len(df_stock)} rows.")

except Exception as e:
    print(f"⚠️ Network error connecting to Yahoo Finance: {e}")
    print("🔄 Generating realistic synthetic data to keep pipeline running...")
    
    # Generate 30 days of mock stock data
    dates = [pd.Timestamp(datetime.now() - timedelta(days=i)) for i in range(30)]
    dates.reverse() # Sort chronological
    
    # Random walk for stock prices starting around $150
    closes = [150.0]
    for _ in range(29):
        closes.append(closes[-1] + np.random.normal(0, 2))
        
    volumes = [np.random.randint(1000000, 5000000) for _ in range(30)]
    
    df_stock = pd.DataFrame({"Date": dates, "Close": closes, "Volume": volumes})
    print(f"✅ Synthetic stock data saved: {len(df_stock)} rows.")

df_stock.to_csv("data/stock_data.csv", index=False)


# --- 2. Fetch News Data (RSS Feeds) ---
print("Fetching News data...")
rss_urls = [
    "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
    "https://feeds.bbci.co.uk/news/business/rss.xml"
]

news = []
for url in rss_urls:
    try:
        feed = feedparser.parse(url)
        for entry in feed.entries[:10]:
            news.append({
                "title": entry.get("title", "No Title"),
                "published": entry.get("published", "No Date")
            })
    except Exception as e:
        print(f"Warning: Could not parse {url}")

if len(news) == 0:
    print("ERROR: No news fetched.")
else:
    df_news = pd.DataFrame(news)
    df_news.to_csv("data/news_data.csv", index=False)
    print(f"✅ News data saved: {len(news)} rows.")