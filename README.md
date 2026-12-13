# Codeforces Problem Recommender (in progress)

Predicts whether a user will solve a problem on the first try, to recommend suitably challenging problems.

## Data
228,221 submissions from 500 users, giving 90,509 user-problem pairs (430 users).

## Results (time-based split: oldest 80% train, newest 20% test)
| Model | AUC | Log loss |
|---|---|---|
| Rating gap only | 0.597 | 0.662 |
| Logistic regression | 0.639 | 0.643 |
| Gradient boosting | 0.643 | 0.638 |

## Limitations
- Only recently active rated users are sampled.
- Problem ratings are assigned after contests, so contest-time attempts use later information.

**Live demo:** https://codeforces-recommender.onrender.com
(free hosting, so the first load can be slow)

## Next
Validation and tuning, feature importance, better topic variety, user feedback.
