import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset.csv").sort_values("time")
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
features = [c for c in df.columns if c not in ("handle", "time", "solved")]

models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression()),
    "boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=42),
}

for name, model in models.items():
    model.fit(train[features], train["solved"])
    p = model.predict_proba(test[features])[:, 1]
    print(f"{name:10} AUC {roc_auc_score(test['solved'], p):.3f}  "
          f"log loss {log_loss(test['solved'], p):.3f}")