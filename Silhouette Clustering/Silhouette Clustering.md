# Silhouette Score — Complete Guide

A beginner-friendly reference for the **silhouette score**, a way to check how good a clustering is without needing true labels. It covers the formula step by step, what the values mean, a hand-checked worked example (good and bad clusterings), how to read the average score, and a scikit-learn implementation for choosing $k$ with K-means. The language is simple, but the ideas are technical. It builds on `../K Means Clustering/`, `../Hierarichal Clustering/`, and `../DBSCAN Clustering/`.

**The one idea to hold onto:** For each point, compare how close it is to its **own** cluster with how close it is to the **nearest other** cluster. If it is much closer to its own group, the score is near $+1$. If it is closer to another group, the score is near $-1$.

> **Beginner tip:** The silhouette score is an *internal* validation measure. It only uses the data and the cluster labels, so it works even when no true answer exists.

> **Source note:** The formulas and interpretation are checked against the latest scikit-learn documentation (version 1.10). The video transcript starts partway through the explanation, so the guide begins from the definition.

---

## 1. Why Validate a Clustering?

Clustering algorithms always return labels, even when the labels are poor. K-means will split any data into $k$ groups, whether or not $k$ is right. We need a way to ask:

- Are the points really close to their own group?
- Are the groups well separated from each other?
- Is $k=3$ better than $k=4$?

The silhouette score answers these questions with one number per point, and one average for the whole clustering.

**Remember:** *Clustering always produces labels. Validation tells you whether those labels mean anything.*

> **In simple words:** An algorithm will always give you groups. The silhouette score is a report card that tells you whether the groups are sensible.

---

## 2. The Silhouette Formula, Step by Step

For a single point $i$ that belongs to cluster $C_I$:

**Step 1 — intra-cluster distance $a(i)$:** the average distance from point $i$ to every *other* point in its own cluster.

$$a(i) = \frac{1}{|C_I| - 1}\sum_{j \in C_I,\, j \neq i} d(i, j)$$

**Step 2 — nearest-cluster distance $b(i)$:** for each *other* cluster $C_J$, compute the average distance from point $i$ to every point in $C_J$. Take the smallest of these averages.

$$b(i) = \min_{J \neq I} \; \frac{1}{|C_J|}\sum_{j \in C_J} d(i, j)$$

**Step 3 — silhouette coefficient $s(i)$:**

$$s(i) = \frac{b(i) - a(i)}{\max\big(a(i),\, b(i)\big)}$$

**Step 4 — overall score:** average $s(i)$ over all points.

$$\text{Silhouette score} = \frac{1}{n}\sum_{i=1}^{n} s(i)$$

> **Note:** $a(i)$ is "how tight is my group?" and $b(i)$ is "how far is the nearest other group?" The score compares the two.

**Remember:** *$s(i)$ rewards points that are much closer to their own cluster than to the nearest other cluster.*

> **In simple words:** For each point, ask "am I closer to my own crowd or to the next crowd?" The answer becomes the score.

---

## 3. Reading the Values

| Value of $s(i)$ | Meaning |
|---|---|
| Close to $+1$ | $a(i)$ is much smaller than $b(i)$: the point sits well inside its cluster |
| Close to $0$ | $a(i) \approx b(i)$: the point lies between two clusters (overlap) |
| Close to $-1$ | $a(i) > b(i)$: the point is closer to another cluster, so it may be in the wrong group |

The overall score is the average, and it ranges from $-1$ to $+1$.

- **Higher is better** for the average score.
- **Negative values** are a warning sign: some points may be assigned to the wrong cluster.

> **Correction to the transcript:** the video says the value is near $+1$ when $a(i) < b(i)$ and near $-1$ when $a(i) > b(i)$. That is correct. Also note that a value of $0$ happens when $a(i) = b(i)$, which means the point is on the boundary between clusters.

**Remember:** *Near $+1$ is good. Near $0$ means overlap. Near $-1$ means probably wrong.*

---

## 4. Worked Example — A Good Clustering

Take four one-dimensional points, split into two clusters:

- Cluster A = {1, 2}
- Cluster B = {10, 12}

Distances are the absolute differences.

**Point 1 (in A):**

- $a(1) = |1 - 2| = 1$
- $b(1)$: average distance to {10, 12} $= \frac{9 + 11}{2} = 10$
- $s(1) = \frac{10 - 1}{\max(1, 10)} = \frac{9}{10} = 0.900$

**Point 2 (in A):**

- $a(2) = |2 - 1| = 1$
- $b(2) = \frac{8 + 10}{2} = 9$
- $s(2) = \frac{9 - 1}{9} = 0.889$

**Point 10 (in B):**

- $a(10) = |10 - 12| = 2$
- $b(10) = \frac{9 + 8}{2} = 8.5$
- $s(10) = \frac{8.5 - 2}{8.5} = 0.765$

**Point 12 (in B):**

- $a(12) = |12 - 10| = 2$
- $b(12) = \frac{11 + 10}{2} = 10.5$
- $s(12) = \frac{10.5 - 2}{10.5} = 0.810$

**Average:**

$$\frac{0.900 + 0.889 + 0.765 + 0.810}{4} \approx 0.841$$

Every point is close to $+1$, so this clustering is good.

**Remember:** *When every point is much closer to its own group, the average is high.*

---

## 5. Worked Example — A Bad Clustering

Use the same four points, but assign them badly:

- Cluster A = {1, 10}
- Cluster B = {2, 12}

**Point 1 (in A):**

- $a(1) = |1 - 10| = 9$
- $b(1)$: average distance to {2, 12} $= \frac{1 + 11}{2} = 6$
- $s(1) = \frac{6 - 9}{9} = -0.333$

**Point 10 (in A):**

- $a(10) = |10 - 1| = 9$
- $b(10) = \frac{8 + 2}{2} = 5$
- $s(10) = \frac{5 - 9}{9} = -0.444$

**Point 2 (in B):**

- $a(2) = |2 - 12| = 10$
- $b(2) = \frac{1 + 8}{2} = 4.5$
- $s(2) = \frac{4.5 - 10}{10} = -0.550$

**Point 12 (in B):**

- $a(12) = |12 - 2| = 10$
- $b(12) = \frac{11 + 2}{2} = 6.5$
- $s(12) = \frac{6.5 - 10}{10} = -0.350$

**Average:** about $-0.419$.

Every point has a negative value. Each point is closer to the other cluster than to its own, which is exactly what the transcript means by "something is wrong with the clustering."

**Remember:** *Negative silhouette values mean points are assigned to a cluster that is not their closest group.*

> **In simple words:** The bad clustering puts each point with the wrong friends. Each point feels more at home in the other group, and the score shows that.

---

## 6. Silhouette Score for Choosing $k$

The silhouette score is often used to choose the number of clusters:

1. Run the algorithm for several values of $k$ (for example, $2$ to $10$).
2. Compute the average silhouette score for each $k$.
3. Choose the $k$ with the highest score.

This complements the elbow method from the K-means guide. The elbow looks at inertia (WCSS). The silhouette looks at separation and tightness together.

> **Rule of thumb:** a score above about $0.5$ usually indicates reasonable structure, but the right threshold depends on the data. Compare scores across $k$ values rather than relying on one fixed cut-off.

> **Correction to the K-means transcript:** the video says the best silhouette was "greater than 0.7." That value depends on the dataset and random seed, so it should not be treated as a fixed target.

**Remember:** *Use the silhouette score to compare clusterings, not as an absolute pass/fail mark.*

> **In simple words:** Try several group counts, see which one has the neatest groups, and pick that one.

---

## 7. Practical Silhouette Scoring with scikit-learn

### Setup

```bash
pip install scikit-learn matplotlib
```

### Create data and compare $k$ values

`silhouette_score` needs at least two clusters, and fewer clusters than samples. The example below tries $k$ from 2 to 8.

```python
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(n_samples=1000, n_features=2, centers=3, random_state=42)
X_scaled = StandardScaler().fit_transform(X)

scores = {}
for k in range(2, 9):
    model = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=42)
    labels = model.fit_predict(X_scaled)
    scores[k] = silhouette_score(X_scaled, labels)
    print(f"k = {k}: silhouette = {scores[k]:.3f}")

best_k = max(scores, key=scores.get)
print("Best k by silhouette:", best_k)
```

`y_true` is kept only for a visual check. It is **not** used in the silhouette calculation, because the silhouette score needs no true labels.

### Plot the scores

```python
plt.figure(figsize=(8, 5))
plt.plot(list(scores.keys()), list(scores.values()), marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Mean silhouette score")
plt.title("Silhouette score for different k")
plt.grid(True)
plt.show()
```

### Per-point silhouette values

`silhouette_samples` gives one value per point. This is useful for spotting points that do not fit their cluster:

```python
from sklearn.metrics import silhouette_samples

k = 3
labels = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=42).fit_predict(X_scaled)
sample_scores = silhouette_samples(X_scaled, labels)

print("Mean score:", sample_scores.mean())
print("Points with negative score:", (sample_scores < 0).sum())
```

> **Note on the numbers:** the exact scores depend on the data and the random seed. Use them to compare settings, not to memorize a target value.

**Remember:** *Compute the silhouette score for each candidate $k$, plot it, and pick the highest. Check per-point values when a score looks suspicious.*

> **In simple words:** Try different group counts, score each one, and look at the best. Then zoom in on individual points if something looks off.

---

## 8. Limitations of the Silhouette Score

| Limitation | What it means |
|---|---|
| Favours convex clusters | Works best when clusters are round and compact, similar to K-means |
| Depends on the distance measure | Euclidean, Manhattan, or cosine can give different scores |
| Can be misleading with varying density | A dense cluster can get a high score while a sparse one is poorly described |
| Not for noise | DBSCAN labels noise as `-1`; exclude those points before scoring |
| Costly for large data | Computing all pairwise distances is expensive; `sample_size` can estimate it |

> **Note:** scikit-learn's `silhouette_score` accepts `sample_size` and `random_state` to score a random subset of points, which speeds things up on large data.

**Remember:** *The silhouette score is a helpful guide, not a final verdict. Combine it with plots, domain knowledge, and other measures.*

---

## 9. Common Mistakes

| Mistake | Why it is a problem | Fix |
|---|---|---|
| Using $k=1$ | Silhouette is not defined with one cluster | Start from $k=2$ |
| Using the true labels in the score | The score is for unsupervised validation | Score using only the predicted labels |
| Including DBSCAN noise (`-1`) | Noise is not a real cluster | Exclude `-1` before scoring |
| Forgetting to scale | Large-scale features dominate the distances | Standardize first |
| Treating 0.5 as a universal cut-off | The right value depends on the data | Compare scores across settings |

**Remember:** *Most silhouette mistakes come from scoring the wrong labels or comparing scores on unscaled data.*

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Silhouette score | Measures how well each point fits its own cluster compared with the nearest other cluster |
| $a(i)$ | Average distance to points in the same cluster (tightness) |
| $b(i)$ | Smallest average distance to points in another cluster (separation) |
| $s(i)$ | $(b - a) / \max(a, b)$; ranges from $-1$ to $+1$ |
| Near $+1$ | Well-clustered point |
| Near $0$ | Point lies between clusters |
| Near $-1$ | Point is probably in the wrong cluster |
| Average score | Mean of all $s(i)$; higher is better |
| Choosing $k$ | Compute the score for several $k$ and pick the highest |
| `silhouette_score` | Mean score for the whole clustering |
| `silhouette_samples` | One score per point |

### Where to Go Next

- **K-means clustering**: the algorithm used in the practical example, in `../K Means Clustering/`.
- **Hierarchical clustering**: another method to validate with the silhouette score, in `../Hierarichal Clustering/`.
- **DBSCAN**: noise handling and silhouette scoring without noise points, in `../DBSCAN Clustering/`.
