import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10,6))
sns.set_style("whitegrid")

trader = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")

print(trader.info())
print(sentiment.info())

print(trader.head())
print(sentiment.head())

trader["datetime"] = pd.to_datetime(
    trader["Timestamp IST"],
    dayfirst=True,
    errors="coerce"
)

trader["date"] = trader["datetime"].dt.date

sentiment["date"] = pd.to_datetime(
    sentiment["date"]
).dt.date

merged = pd.merge(
    trader,
    sentiment,
    on="date",
    how="inner"
)

print("Merged Shape:", merged.shape)

print(merged.isnull().sum())


profit_by_sentiment = merged.groupby(
    "classification"
)["Closed PnL"].mean().sort_values(
    ascending=False
)

print(profit_by_sentiment)

plt.figure(figsize=(10,5))

profit_by_sentiment.plot(
    kind="bar"
)

plt.title("Average Profit by Sentiment")
plt.ylabel("Average Closed PnL")
plt.show()

total_profit = merged.groupby(
    "classification"
)["Closed PnL"].sum()

print(total_profit)

total_profit.plot(
    kind="bar",
    figsize=(10,5)
)

plt.title("Total Profit by Sentiment")
plt.ylabel("Total Closed PnL")
plt.show()

merged["Win"] = merged["Closed PnL"] > 0

win_rate = merged.groupby(
    "classification"
)["Win"].mean() * 100

print(win_rate)

win_rate.plot(
    kind="bar",
    figsize=(10,5)
)

plt.title("Win Rate by Sentiment")
plt.ylabel("Win Percentage")
plt.show()

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=merged,
    x="value",
    y="Closed PnL"
)

plt.title("Fear & Greed Score vs Profit")
plt.show()

corr = merged[
    [
        "Closed PnL",
        "Execution Price",
        "Size Tokens",
        "Size USD",
        "Fee",
        "value"
    ]
].corr()

print(corr)

plt.figure(figsize=(10,8))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()

direction_profit = merged.groupby(
    ["classification","Direction"]
)["Closed PnL"].mean()

print(direction_profit)

direction_profit.unstack().plot(
    kind="bar",
    figsize=(12,6)
)

plt.title("Direction Performance by Sentiment")
plt.ylabel("Average Profit")
plt.show()

top_coins = merged.groupby(
    "Coin"
)["Closed PnL"].sum().nlargest(10)

print(top_coins)

top_coins.plot(
    kind="bar",
    figsize=(12,6)
)

plt.title("Top 10 Coins by Profit")
plt.ylabel("Total Profit")
plt.show()

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=merged,
    x="Size USD",
    y="Closed PnL"
)

plt.title("Trade Size vs Profit")
plt.show()

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=merged,
    x="Fee",
    y="Closed PnL"
)

plt.title("Fee vs Profit")
plt.show()

daily_profit = merged.groupby(
    "date"
)["Closed PnL"].sum()

plt.figure(figsize=(14,6))

daily_profit.plot()

plt.title("Daily Profit Trend")
plt.ylabel("Profit")
plt.show()

sentiment["classification"].value_counts()

sentiment["classification"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    figsize=(8,8)
)

plt.title("Market Sentiment Distribution")
plt.show()

top_traders = merged.groupby(
    "Account"
)["Closed PnL"].sum().nlargest(10)

print(top_traders)

top_traders.plot(
    kind="bar",
    figsize=(12,6)
)

plt.title("Top 10 Traders")
plt.ylabel("Total Profit")
plt.show()

