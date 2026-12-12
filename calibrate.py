import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

df = pd.read_csv("dataset.csv").sort_values("time")
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:].copy()
features = [c for c in df.columns if c not in ("handle", "time", "solved")]

model = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=42)
model.fit(train[features], train["solved"])
test["p"] = model.predict_proba(test[features])[:, 1]

bins = pd.cut(test["p"], [0, .3, .4, .5, .6, .7, .8, 1])
print(test.groupby(bins, observed=True)[["p", "solved"]].mean().round(3))
print(test.groupby(bins, observed=True).size())