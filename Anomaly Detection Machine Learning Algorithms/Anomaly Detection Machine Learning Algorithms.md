# Anomaly Detection Machine Learning Algorithms — Complete Guide

A beginner-friendly reference for **anomaly detection**: finding rare, unusual points that do not fit the normal pattern. It covers three methods: **Isolation Forest**, **DBSCAN-based detection**, and **Local Outlier Factor (LOF)**. For each method it explains the idea, the scoring rule, a practical example, and how it compares with the others. The language is simple, but the ideas are technical. It builds on `../DBSCAN Clustering/`, `../Silhouette Clustering/`, `../K Means Clustering/`, and `../decision_tree/`.

**The one idea to hold onto:** an anomaly is a point that is *easy to separate from the rest* (Isolation Forest), *lives in a sparse area* (DBSCAN), or *is much less dense than its neighbours* (LOF). All three are unsupervised: they need no labels saying which points are anomalies.

> **Beginner tip:** An *outlier* and an *anomaly* mean nearly the same thing here: a point that differs from most of the data. Whether it matters depends on the problem. A fraud transaction matters. A slightly unusual but harmless customer may not.

> **Source note:** The concepts come from the video transcripts in this series. The scikit-learn details are checked against the latest documentation (version 1.10). The healthcare dataset in the video is hidden, so the examples here use synthetic data. Where a transcript sentence is imprecise, the guide corrects it and says so.

---

## 1. What Is Anomaly Detection?

Anomaly detection finds data points that differ from the normal pattern. These points are called **outliers** or **anomalies**.

Real examples:

- **Banking:** a login attempt from a far-away country, using your user ID and password, triggers an alert.
- **Security:** an IP address that behaves like a hacker's is flagged among a list of IPs.
- **Health:** a patient whose measurements are unusual compared with a healthy population may need a closer look.
- **Sports data:** in a T20 cricket match, an over with 100 runs is impossible (a maximum of 36 runs is possible in one over), so it is flagged as an error or a unique event.

> **Note on the cricket example:** the transcript says 36 is the maximum for an over. Extras (wides and no-balls) can push a single over higher, so the rule is a sanity check that needs domain knowledge, not an absolute law.

Two kinds of outliers matter:

| Type | Meaning | Example |
|---|---|---|
| Global outlier | Far from all the data | A $100$-run over in a normal T20 match |
| Local outlier | Far from its nearby neighbours, even if not far from everything | A point just outside a dense cluster of customers |

**Remember:** *Anomaly detection finds the rare points that matter for your problem. Whether a point is an anomaly depends on the context.*

> **In simple words:** Most of the data is normal. Anomaly detection is the alarm that goes off when something does not belong.

---

## 2. Unsupervised Setting

All the methods in this guide are unsupervised. There is no column saying "anomaly = yes" or "no." The algorithm learns what normal looks like from the features and flags what is unusual.

Because there is no label, we check results with:

- domain knowledge (does the flagged point make sense?);
- a small set of known anomalies, if available, for a sanity check;
- the proportion of flagged points (the `contamination` parameter, below).

**Remember:** *Without labels, you judge the flagged points with domain knowledge.*

---

## 3. Isolation Forest

### 3.1 The idea

Isolation Forest asks: **how many random splits does it take to isolate a point?**

- Normal points sit in dense groups. Many splits are needed to separate them from their neighbours.
- Anomalies sit alone, far from the crowd. Just a few random splits separate them.

The algorithm builds many small random trees, called **isolation trees**. In each tree, a feature is picked at random, and a split value is picked at random between that feature's minimum and maximum. The tree keeps splitting until each point is alone in its own leaf.

> **Difference from a decision tree:** a normal decision tree chooses the best split (using entropy or Gini). An isolation tree chooses splits **at random**, and its goal is isolation, not prediction. The path length is the measurement.

### 3.2 Path length and the anomaly score

For a point $x$, let $h(x)$ be the number of splits (path length) needed to isolate it in one tree. Average this over all trees to get $E[h(x)]$.

The anomaly score for a point, with $n$ training samples, is:

$$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$

where $c(n)$ is the average path length of an unsuccessful search in a binary search tree of $n$ points, used to normalize the scores:

$$c(n) = 2H(n-1) - \frac{2(n-1)}{n}$$

with $H(i)$ the harmonic number ($\approx \ln(i) + 0.5772$).

Reading the score:

| Score $s(x, n)$ | Interpretation |
|---|---|
| Close to $1$ | Very short path: likely an anomaly |
| Around $0.5$ or less | Typical path: normal point |

- If $E[h(x)]$ is much shorter than $c(n)$, the exponent is a large negative number, and $s$ is close to $1$. That point is isolated quickly, so it is an anomaly.
- If $E[h(x)]$ is about $c(n)$ or longer, $s$ is about $0.5$ or lower. That point is normal.

> **Correction to the transcript:** the video describes the threshold as "anything above $0.5$ is an outlier." In the original paper, scores close to 1 indicate anomalies, and scores well below 0.5 indicate normal points. In scikit-learn you do not compute $s$ by hand. You choose a `contamination` value (Section 3.4), and scikit-learn sets the threshold for you.

**Remember:** *Short isolation paths mean anomaly. Long paths mean normal.*

> **In simple words:** An anomaly is easy to cut off from the crowd. A normal point takes many cuts before it is alone.

### 3.3 Worked intuition

Imagine five points on a line: $1, 2, 3, 4, 100$.

- To isolate $100$, one split at $50$ separates it immediately: path length $1$.
- To isolate $1$, you need several splits between $1$ and $4$: path length longer.

So $100$ has a short path and a high anomaly score. It is the outlier.

### 3.4 Practical Isolation Forest with scikit-learn

The video uses a hidden healthcare dataset with two features. This example uses synthetic data so it runs on its own.

```python
import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(42)

normal = rng.normal(loc=[50, 60], scale=[5, 6], size=(300, 2))
outliers = rng.uniform(low=[20, 20], high=[90, 100], size=(15, 2))
X = np.vstack([normal, outliers])

model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
labels = model.fit_predict(X)              # 1 = inlier, -1 = outlier

outlier_idx = np.where(labels == -1)[0]
print("Number of flagged outliers:", len(outlier_idx))
print("Outlier indices:", outlier_idx)
```

Key parameters, from the latest scikit-learn documentation:

| Parameter | Default | Meaning |
|---|---|---|
| `n_estimators` | `100` | Number of isolation trees |
| `max_samples` | `"auto"` (`min(256, n_samples)`) | Number of **rows** used to build each tree |
| `max_features` | `1.0` | Number of **features** used per tree |
| `contamination` | `"auto"` | Expected share of outliers, used to set the threshold. A float must be in $(0, 0.5]$ |

> **Correction to the transcript:** the video says `max_samples` controls how many features to use. That is wrong. `max_samples` is the number of samples per tree. The number of features per tree is `max_features`.

To see the anomaly scores:

```python
scores = model.score_samples(X)   # lower = more abnormal
print("Most abnormal score:", scores.min())
```

`score_samples` returns the opposite of the paper's score: the **lower** the value, the more abnormal the point.

> **Note on contamination:** `contamination=0.05` means "I expect about 5% of points to be outliers." Set it from domain knowledge when you can. With `"auto"`, the threshold follows the original paper.

**Remember:** *Isolation Forest is fast, works in many features, and needs no distance measure. Pick `contamination` from domain knowledge.*

### 3.5 Visualizing the outliers

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
plt.scatter(X[labels == 1, 0], X[labels == 1, 1], c="steelblue", label="Normal")
plt.scatter(X[labels == -1, 0], X[labels == -1, 1], c="red", edgecolor="k", label="Outlier")
plt.legend()
plt.title("Isolation Forest outliers")
plt.show()
```

**Remember:** *Plot the flagged points against the normal points. Check that the flagged ones make sense.*

---

## 4. DBSCAN for Anomaly Detection

### 4.1 The idea

DBSCAN (covered in `../DBSCAN Clustering/`) labels three kinds of points:

- **core points** (dense enough, with at least `min_samples` neighbours within `eps`);
- **border points** (on the edge of a cluster);
- **noise points** (labelled `-1`, not part of any cluster).

For anomaly detection, we focus on the **noise** points. They are the points that are far from every dense group.

> **Why this works:** DBSCAN does not force every point into a cluster. Points that cannot be reached from any dense region are left as noise, which is exactly what an anomaly is.

### 4.2 Practical DBSCAN anomaly detection

The video uses `make_circles` to create two non-linear rings and adds noise. The points that DBSCAN marks as `-1` are the anomalies.

```python
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_circles

X, _ = make_circles(n_samples=750, factor=0.5, noise=0.05, random_state=42)

db = DBSCAN(eps=0.1, min_samples=5)
labels = db.fit_predict(X)

outlier_mask = labels == -1
print("Clusters found:", len(set(labels)) - (1 if -1 in labels else 0))
print("Anomalies (noise) found:", outlier_mask.sum())

plt.figure(figsize=(8, 6))
plt.scatter(X[~outlier_mask, 0], X[~outlier_mask, 1], c=labels[~outlier_mask], cmap="viridis", s=15)
plt.scatter(X[outlier_mask, 0], X[outlier_mask, 1], c="red", marker="x", s=60, label="Anomaly (-1)")
plt.legend()
plt.title("DBSCAN anomaly detection")
plt.show()
```

> **Tuning note:** `eps` and `min_samples` change the number of anomalies. A larger `eps` absorbs more points into clusters, so fewer are flagged. Use the same scaling and tuning advice as in `../DBSCAN Clustering/`.

**Remember:** *With DBSCAN, anomalies are simply the points labelled `-1`. Tune `eps` and `min_samples` so the flagged points match your problem.*

> **In simple words:** DBSCAN groups the crowds. Whoever is not in any crowd is the anomaly.

### 4.3 Limitations for anomaly detection

- It assumes one density level. Points in a sparse but normal region may be flagged.
- It needs a good `eps`, which depends on the feature scale.
- It does not give a continuous anomaly score; it gives only the labels `-1` or cluster numbers.

---

## 5. Local Outlier Factor (LOF)

### 5.1 Local versus global outliers

- A **global outlier** is far from all the data, like the 100-run over.
- A **local outlier** is far from its own neighbourhood but may be close to some cluster. It is unusual relative to nearby points, not relative to the whole dataset.

Isolation Forest and DBSCAN find global outliers well. LOF is designed for local outliers: points that are less dense than their neighbours.

### 5.2 The idea

LOF uses **k-nearest neighbours** to estimate **local density**.

1. For each point, find its $k$ nearest neighbours.
2. Estimate the local density of the point from the distances to those neighbours (the *local reachability density*).
3. Compare the point's density with the densities of its neighbours.
4. If the point is much less dense than its neighbours, its LOF is large, and it is a local outlier.

The LOF of a point is the average ratio of its neighbours' densities to its own density:

$$\text{LOF}_k(p) = \frac{\text{average of } \text{lrd}_k(o) \text{ for } o \in N_k(p)}{\text{lrd}_k(p)}$$

where $\text{lrd}_k(p)$ is the local reachability density of $p$ and $N_k(p)$ is its $k$ nearest neighbours.

- LOF near $1$: the point has about the same density as its neighbours. Normal.
- LOF much greater than $1$: the point is much less dense than its neighbours. Outlier.

> **Correction to the transcript:** the video describes LOF as comparing average distances to neighbours. That is the intuition, but the formal method uses *reachability distances* and *local reachability density*, then takes the ratio with neighbours' densities. The guide uses the formal idea. scikit-learn computes it for you.

**Remember:** *LOF compares each point's local density with its neighbours' densities. A much sparser point is a local outlier.*

> **In simple words:** A person standing alone in a crowd of tightly packed people is an outlier, even if they are not far from the whole city.

### 5.3 Practical LOF with scikit-learn

```python
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
labels_lof = lof.fit_predict(X)            # 1 = inlier, -1 = outlier

lof_scores = -lof.negative_outlier_factor_  # higher = more abnormal
print("Flagged outliers:", (labels_lof == -1).sum())
```

Key points from the latest scikit-learn documentation:

- `n_neighbors` defaults to **20**, not 5 as in the transcript example. Choose it based on the size of your clusters. A common starting point is 20.
- `fit_predict` returns `-1` for outliers and `1` for inliers, using the training data.
- `negative_outlier_factor_` is the opposite of the LOF score: inliers are close to $-1$, and more negative values are more abnormal.
- `novelty=False` (default) is for finding outliers within the data you have. To score **new, unseen** points, set `novelty=True`, fit on normal data, and use `predict` or `score_samples`.

```python
lof_novelty = LocalOutlierFactor(n_neighbors=20, novelty=True)
lof_novelty.fit(X[labels_lof == 1])        # fit on normal points only
new_points = np.array([[55, 58], [90, 10]])
print(lof_novelty.predict(new_points))     # 1 = inlier, -1 = outlier
```

> **Note:** with `novelty=True`, do not call `fit_predict` and `predict` on the same training data expecting the same results. Use `novelty=True` only for new data.

**Remember:** *Use `fit_predict` with `novelty=False` to find outliers in your data. Use `novelty=True` to score new points.*

### 5.4 Distance measures in LOF

LOF uses the Minkowski distance by default. With `p=2` (the default) it is Euclidean, and with `p=1` it is Manhattan. You can also change the `metric` parameter.

```python
lof_manhattan = LocalOutlierFactor(n_neighbors=20, p=1, contamination=0.05)
labels_manhattan = lof_manhattan.fit_predict(X)
```

**Remember:** *Scale features first, because LOF uses distances.*

---

## 6. Comparing the Three Methods

| Topic | Isolation Forest | DBSCAN | LOF |
|---|---|---|---|
| Main idea | Points that are isolated by random splits | Points that are not in any dense region | Points less dense than their neighbours |
| Best at | Global outliers, many features | Non-linear clusters with noise | Local outliers |
| Output | Labels and a continuous score | Labels (`-1` for noise) | Labels and a continuous score |
| Key parameters | `n_estimators`, `contamination` | `eps`, `min_samples` | `n_neighbors`, `contamination` |
| Distance-based? | No | Yes | Yes |
| Scales to large data? | Yes, fast | Memory-heavy | Moderate |
| Needs scaling? | No (for tree splits) | Yes | Yes |
| New data? | `predict`, `score_samples` | No `predict` | Only with `novelty=True` |

> **Practical tip:** try more than one method and compare the flagged points. If all three flag the same points, you can be more confident. If they disagree, check the data and your domain knowledge.

**Remember:** *Isolation Forest for speed and many features, DBSCAN when outliers are the leftover noise of clustering, LOF for local, density-based outliers.*

---

## 7. Common Mistakes

| Mistake | Why it is a problem | Fix |
|---|---|---|
| Using `max_samples` as the number of features | It is the number of rows per tree | Use `max_features` for features |
| Setting `contamination` without a reason | It sets how many points are flagged | Choose from domain knowledge or try several values |
| Forgetting to scale for DBSCAN or LOF | Distance is dominated by large-scale features | Use `StandardScaler` first |
| Using `fit_predict` on new data with LOF | It only labels the training points | Use `novelty=True` and `predict` |
| Treating every flagged point as an error | An anomaly can be the important event (for example, fraud) | Investigate flagged points |
| Trusting one method | Different methods find different kinds of outliers | Compare methods |

**Remember:** *Anomaly detection flags candidates. A person with domain knowledge decides what to do with them.*

---

## 8. Advantages and Limitations

| Method | Advantages | Limitations |
|---|---|---|
| Isolation Forest | Fast, handles many features, no distance needed | Random splits can miss subtle local patterns |
| DBSCAN | Finds non-linear groups and noise together | Needs a good `eps`; struggles with varying density |
| LOF | Detects local outliers well | Sensitive to `n_neighbors`; needs scaling; slower on large data |

**Remember:** *There is no single best anomaly detector. Match the method to the kind of outlier you care about.*

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Anomaly detection | Finds unusual points without labels |
| Global vs local outlier | Global is far from everything; local is far from its neighbours |
| Isolation Forest | Anomalies are isolated in fewer random splits |
| Path length $h(x)$ | Number of splits needed to isolate a point |
| Anomaly score $s(x, n)$ | Close to $1$ means anomaly; around $0.5$ or below means normal |
| `contamination` | Expected share of outliers; sets the threshold |
| DBSCAN anomaly detection | Points labelled `-1` (noise) are the anomalies |
| Local Outlier Factor | Compares a point's local density with its neighbours' densities |
| `n_neighbors` (LOF) | Number of neighbours used; default 20 |
| `novelty=True` (LOF) | Needed to score new points with `predict` |
| Scaling | Needed for DBSCAN and LOF because they use distances |

### Where to Go Next

- **DBSCAN Clustering**: the clustering method behind the noise-based detection, in `../DBSCAN Clustering/`.
- **Silhouette Clustering**: how to check clusters after removing anomalies, in `../Silhouette Clustering/`.
- **K-means Clustering**: a clustering method that does not detect noise, in `../K Means Clustering/`.
- **Decision Trees**: the tree-building ideas behind Isolation Forest, in `../decision_tree/`.
