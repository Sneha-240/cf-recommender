import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

df = pd.read_csv("dataset.csv")
features = [c for c in df.columns if c not in ("handle", "time", "solved")]
model = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=42)
model.fit(df[features], df["solved"])
joblib.dump({"model": model, "features": features}, "model.joblib")
print("model saved")