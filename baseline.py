import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

df = pd.read_csv("dataset.csv").sort_values("time")

# train on the oldest 80%, test on the newest 20%
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
y_train, y_test = train["solved"], test["solved"]

def report(name, p):
    print(f"{name:12} AUC {roc_auc_score(y_test, p):.3f}  "
          f"log loss {log_loss(y_test, p):.3f}  "
          f"accuracy {accuracy_score(y_test, p >= 0.5):.3f}")

# 1. same prediction for everyone
constant = pd.Series(y_train.mean(), index=test.index)
report("constant", constant)

# 2. rating gap only
model = LogisticRegression()
model.fit(train[["rating_gap"]], y_train)
report("rating gap", model.predict_proba(test[["rating_gap"]])[:, 1])