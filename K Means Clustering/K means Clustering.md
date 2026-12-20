# K-Means Clustering — Complete Guide

A beginner-friendly reference for **K-means clustering**, the first unsupervised algorithm in this series. It covers the geometric idea, the step-by-step algorithm with a worked example, how to choose $k$ (the elbow method and the KneeLocator), the random initialization trap and K-means++, distance measures, and a scikit-learn implementation with validation using the silhouette score. The language is simple, but the ideas are technical. It builds on `../PCA/` (for the unsupervised idea and scaling) and `../decision_tree/` (for the idea of comparing models).

**The one idea to hold onto:** K-means groups points into $k$ clusters by repeatedly doing two things: assign each point to its nearest centroid, then move each centroid to the average of its points. It stops when nothing changes.

> **Beginner tip:** A *centroid* is the centre point of a cluster (the average of its points). *Inertia*, also called *WCSS* (within-cluster sum of squares), is the total squared distance from each point to its own centroid. Smaller inertia means tighter clusters.

> **Source note:** The steps come from the video transcripts in this series. The scikit-learn details are checked against the latest documentation (version 1.10). Where a transcript sentence is imprecise, the guide corrects it and says so.

---

## 1. Unsupervised Learning and Clustering

K-means is **unsupervised**: the data has no target column. We are not trying to predict a known answer. We are looking for natural groups in the data.

> **Example:** a shop has age, years of experience, and salary for many people, but no label. K-means can group people with similar values together. The shop can then treat each group differently, for example with a loyalty discount for regular buyers.

The main unsupervised tasks in the series are:

| Algorithm | What it does |
|---|---|
| K-means | Splits data into $k$ groups around centroids |
| Hierarchical clustering | Builds a tree of clusters |
| DBSCAN | Finds dense regions and marks sparse points as noise |
| Silhouette score | Checks how well the clusters are separated |

**Remember:** *Clustering groups similar rows together without needing a target column.*

> **In simple words:** No one tells the algorithm the answers. It looks at the points and says, "these look alike, so they belong together."

---

## 2. Geometric Intuition

Plot two-feature data as points on a graph. If the points form two separate blobs, K-means will draw a boundary between them and give each blob its own centroid.

- Points in the same blob end up in the same **cluster**.
- Each cluster has one **centroid** at its centre.
- With three blobs, we need three centroids, and so on.

The output of K-means is two things:

1. a **cluster label** for every point; and
2. the **centroid** coordinates of every cluster.

**Remember:** *K-means turns "these points look grouped" into a label per point and one centre per group.*

> **In simple words:** If you can see the blobs, K-means finds the middle of each blob and says "this point belongs to the closest middle."

---

## 3. The K-Means Algorithm, Step by Step

The standard method is called **Lloyd's algorithm**:

1. **Initialize** $k$ centroids. They can be placed randomly, but a better method is K-means++ (Section 6).
2. **Assign** each point to its nearest centroid.
3. **Update** each centroid to the mean (average) of all points assigned to it.
4. **Repeat** steps 2 and 3 until the assignments stop changing (or the centroids barely move).

The centroid update in step 3 is the average of the points in the cluster. For a cluster $C_j$:

$$\mu_j = \frac{1}{|C_j|}\sum_{x \in C_j} x$$

### Worked example in one dimension

Take six values: $1, 2, 3, 10, 11, 12$. Use $k = 2$ and start the centroids at $1$ and $4$.

**Iteration 1, assign:**

- $1$ and $2$ are closer to $1$, so they go to cluster A.
- $3$ is at distance $2$ from $1$ and distance $1$ from $4$, so it goes to cluster B.
- $10, 11, 12$ are closer to $4$, so they go to cluster B.

Clusters: A = {1, 2}, B = {3, 10, 11, 12}.

**Iteration 1, update:**

- New centroid A: $\frac{1+2}{2} = 1.5$
- New centroid B: $\frac{3+10+11+12}{4} = 9$

**Iteration 2, assign:**

- $3$ is at distance $1.5$ from $1.5$ and distance $6$ from $9$, so it moves to cluster A.
- $10$ is at distance $8.5$ from $1.5$ and distance $1$ from $9$, so it stays in cluster B.

Clusters: A = {1, 2, 3}, B = {10, 11, 12}.

**Iteration 2, update:**

- New centroid A: $\frac{1+2+3}{3} = 2$
- New centroid B: $\frac{10+11+12}{3} = 11$

**Iteration 3, assign:** nothing changes, so the algorithm stops.

**Final inertia:**

$$\text{WCSS} = (1-2)^2 + (2-2)^2 + (3-2)^2 + (10-11)^2 + (11-11)^2 + (12-11)^2 = 4$$

**Remember:** *Assign, update, repeat. The algorithm stops when the labels stop changing.*

> **In simple words:** Each centroid starts as a guess. Points join their nearest guess. Each guess then moves to the middle of its new group. This repeats until everyone is happy with their group.

---

## 4. Distance Measures

To assign a point to a centroid, K-means needs a distance.

### Euclidean distance (straight line)

For two points $P_1 = (x_1, y_1)$ and $P_2 = (x_2, y_2)$:

$$d_{\text{Euclidean}} = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$$

For more features, keep adding squared differences under the square root.

### Manhattan distance (city blocks)

$$d_{\text{Manhattan}} = |x_2 - x_1| + |y_2 - y_1|$$

Manhattan distance is the total number of horizontal and vertical steps, like walking along city blocks.

| Distance | Use it when | Example |
|---|---|---|
| Euclidean | The shortest straight-line distance makes sense | Physical distance between two points on a map with no barriers |
| Manhattan | Movement is restricted to a grid | Travel along city streets |

> **Important:** scikit-learn's `KMeans` uses **Euclidean** distance (on squared distances). Manhattan distance needs different algorithms, such as K-medians or K-medoids.

**Remember:** *Euclidean is the straight-line distance. Manhattan is the grid distance. Standard K-means uses Euclidean.*

> **In simple words:** Euclidean is "as the crow flies." Manhattan is "as the taxi drives."

---

## 5. Choosing the Right $k$: The Elbow Method

In real data, we rarely know $k$ in advance. The **elbow method** tries many values of $k$ and looks at the inertia (WCSS).

- With $k = 1$, all points share one centroid. The inertia is very high.
- As $k$ increases, each cluster is smaller and tighter, so the inertia drops.
- After some point, adding more clusters gives only a small drop.

Plot inertia against $k$. The point where the curve bends sharply, like an arm's elbow, is a good choice for $k$.

> **Why the drop?** More centroids mean each point is closer to its nearest one. The total squared distance can only stay the same or fall as $k$ increases.

> **Note:** the elbow is sometimes unclear. That is why the guide also uses the silhouette score (Section 9).

**Remember:** *Inertia always falls as $k$ grows. Pick the $k$ where the fall suddenly slows down.*

> **In simple words:** Adding more groups always makes each group tighter, but at some point the gain is small. The elbow is the sweet spot where extra groups stop helping much.

---

## 6. The Random Initialization Trap and K-Means++

### The problem

Random starting centroids can be placed badly. Two centroids can start very close together, inside the same blob, while another blob gets no centroid at all. The algorithm may then converge to a poor result, where one real group is split and two are merged.

This is the **random initialization trap**.

### The fix: K-means++

K-means++ chooses the starting centroids more carefully:

1. Pick the first centroid at random from the data points.
2. For each next centroid, choose a point with a probability that grows with its squared distance to the nearest centroid already chosen.
3. Repeat until all $k$ centroids are chosen.

> **Correction to the transcript:** the video says the next centroid is placed at the "maximum distance." That is a simplified idea. K-means++ chooses randomly, but points that are far away are much more likely to be picked. This keeps the starting centroids spread out without making the result fully deterministic.

scikit-learn's `KMeans` uses `init="k-means++"` by default, and it uses a "greedy" version that tries several candidates at each step and keeps the best.

**Remember:** *K-means++ spreads the starting centroids out, which reduces the chance of a bad local result.*

> **In simple words:** Instead of dropping starting points at random and hoping, K-means++ makes sure the starting points are not all crowded in the same spot.

---

## 7. Why K-Means Can Stop at a Local Result

K-means always stops, but it may stop at a **local minimum**, which is not the best possible grouping. That is why it is common to run the algorithm several times with different starting points and keep the best result (the lowest inertia).

In scikit-learn, this is controlled by `n_init`:

- `n_init="auto"` (the default since version 1.4) runs once for K-means++ initialization, and 10 times for random initialization.
- You can set `n_init` to a number (for example, 10) to run more starts.

**Remember:** *One run can get stuck. Multiple starts, combined with K-means++, make the result more reliable.*

> **In simple words:** K-means is a hill-walker. It goes downhill, but it can stop in a small valley rather than the deepest one. Trying from several starting points improves the chance of finding the deepest valley.

---

## 8. Practical K-Means with scikit-learn

### Setup

Install the libraries used in this guide:

```bash
pip install scikit-learn matplotlib kneed
```

The `kneed` package provides the KneeLocator used in Section 10.

### Create and prepare the data

The video uses `make_blobs` to create a dataset with three groups. We keep `y_true` only to check the result visually. It is **not** used for clustering.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(n_samples=1000, n_features=2, centers=3, random_state=42)

X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

> **Why scale?** K-means uses distances. If one feature is measured in thousands and another in fractions, the large one dominates the distance. Standardizing makes each feature count fairly.

> **Why fit the scaler only on training data?** The test data should behave like new, unseen data. Fitting on the training set and then transforming the test set avoids data leakage, as in the other guides.

### Fit a K-means model

```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, init="k-means++", n_init="auto", random_state=42)
train_labels = kmeans.fit_predict(X_train_scaled)

print("Cluster centres (scaled):", kmeans.cluster_centers_)
print("Inertia (WCSS):", kmeans.inertia_)
```

- `cluster_centers_` holds the centroid coordinates.
- `labels_` holds the cluster of each training point (`fit_predict` returns the same thing).
- `inertia_` holds the WCSS.

### Predict clusters for new data

Clustering is unsupervised, but once a model has learned its centroids, it can assign new points to the nearest one:

```python
test_labels = kmeans.predict(X_test_scaled)
print(test_labels[:10])
```

> **Note:** `predict` does not refit the model. It only finds the nearest centroid for each new point.

**Remember:** *Scale the features, fit on training data, read `cluster_centers_` and `inertia_`, and use `predict` for new data.*

> **In simple words:** Scale the numbers so they are fair, let K-means find the centres, then use those centres to place new people into groups.

---

## 9. The Elbow Plot and Silhouette Score

### Elbow plot

Run K-means for several values of $k$ and record the inertia:

```python
k_values = list(range(1, 11))
wcss = []

for k in k_values:
    model = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=42)
    model.fit(X_train_scaled)
    wcss.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_values, wcss, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS (inertia)")
plt.title("Elbow method")
plt.show()
```

### Silhouette score

The silhouette score measures how well each point fits its own cluster compared with the nearest other cluster.

For a point $i$:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i),\, b(i))}$$

- $a(i)$ is the average distance from point $i$ to other points in its own cluster.
- $b(i)$ is the average distance from point $i$ to points in the nearest other cluster.

The mean silhouette score over all points is between $-1$ and $+1$:

- near $+1$: points sit well inside their own cluster;
- near $0$: clusters overlap;
- negative: points may be in the wrong cluster.

The silhouette score needs at least 2 clusters and fewer clusters than samples.

```python
from sklearn.metrics import silhouette_score

silhouette = {}
for k in range(2, 11):
    model = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=42)
    labels = model.fit_predict(X_train_scaled)
    silhouette[k] = silhouette_score(X_train_scaled, labels)

for k, score in silhouette.items():
    print(f"k = {k}: silhouette = {score:.3f}")

best_k = max(silhouette, key=silhouette.get)
print("Best k by silhouette:", best_k)
```

> **Note:** do not expect the exact values in the video. The score depends on the data and the random seed.

**Remember:** *Use the elbow plot and the silhouette score together. When both agree, you can trust the choice of k more.*

> **In simple words:** The elbow plot asks "where do extra groups stop helping?" The silhouette score asks "how neatly does each point fit its group?" If both point to the same number, that is a good choice.

---

## 10. Automatic Elbow Detection with KneeLocator

Reading the elbow by eye can be difficult. The `kneed` library finds the elbow automatically.

```python
from kneed import KneeLocator

knee = KneeLocator(
    k_values,
    wcss,
    curve="convex",
    direction="decreasing",
)
print("Elbow found at k =", knee.elbow)
```

- `curve="convex"` matches the shape of the inertia curve. It bends like a bowl, not a hill (`"concave"`).
- `direction="decreasing"` matches the falling inertia curve.

**Remember:** *KneeLocator is a helper for the elbow method. Always check its answer against the plot.*

> **In simple words:** KneeLocator is a robot that looks at the curve and points to the bend. It is useful, but a quick look at the graph still helps.

---

## 11. Final Model and Visual Check

Once you choose $k$, fit the final model and look at the result:

```python
final_model = KMeans(n_clusters=3, init="k-means++", n_init="auto", random_state=42)
final_labels = final_model.fit_predict(X_train_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], c=final_labels, cmap="viridis", alpha=0.7)
plt.scatter(
    final_model.cluster_centers_[:, 0],
    final_model.cluster_centers_[:, 1],
    c="red",
    marker="X",
    s=200,
    label="Centroids",
)
plt.legend()
plt.title("K-means clusters (k = 3)")
plt.show()
```

The red crosses are the centroids. Each point is coloured by its cluster label.

> **Note:** when your data has more than two features, use PCA (see `../PCA/`) to reduce it to two dimensions before plotting.

**Remember:** *A plot with centroids marked is a quick sanity check. If the clusters look wrong, revisit $k$, scaling, or initialization.*

> **In simple words:** Plot the points in their groups and mark each group's centre. If the picture looks sensible, the clustering is probably sensible too.

---

## 12. Common Mistakes

| Mistake | Why it is a problem | Fix |
|---|---|---|
| Forgetting to scale | Large-scale features dominate distances | Use `StandardScaler` first |
| Using `y` for clustering | K-means is unsupervised; the target is not a clustering input | Use only feature columns |
| Fitting the scaler on test data | Leaks test information | Fit on training data only |
| Using random init with one run | Can converge to a poor local result | Use `init="k-means++"` and `n_init="auto"` or more runs |
| Trusting one method for $k$ | The elbow can be unclear | Compare the elbow plot with the silhouette score |
| Expecting Manhattan distance | scikit-learn `KMeans` uses Euclidean | Use K-medians or K-medoids for other distances |

**Remember:** *Most K-means problems come from scaling, initialization, or choosing $k$ carelessly.*

---

## 13. Advantages and Limitations

| Advantages | Limitations |
|---|---|
| Simple and fast | You must choose $k$ in advance |
| Scales well to large datasets | Assumes roughly round clusters of similar size |
| Easy to understand and implement | Sensitive to outliers (they pull centroids) |
| Works well with K-means++ | Can converge to local minima |
| Gives centroids that are easy to interpret | Only uses straight-line (Euclidean) distance |

**Remember:** *K-means is a fast, simple first clustering method. It works best when the groups are roughly round and similar in size.*

> **In simple words:** K-means is quick and easy, but it expects neat, round groups. Long, twisted, or very uneven clusters can confuse it, and you need to decide how many groups to look for.

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Clustering | Groups similar rows together without a target column |
| Centroid | The average point of a cluster; its centre |
| Lloyd's algorithm | Assign points to the nearest centroid, move centroids to the mean, repeat |
| Euclidean distance | Straight-line distance; used by scikit-learn `KMeans` |
| Manhattan distance | Grid (city-block) distance; not used by standard `KMeans` |
| WCSS / inertia | Total squared distance from points to their centroid; falls as $k$ grows |
| Elbow method | Pick $k$ where inertia stops falling quickly |
| KneeLocator | Finds the elbow automatically (`kneed` package) |
| Random initialization trap | Random starts can place centroids badly |
| K-means++ | Spreads starting centroids out by weighted random choice |
| Silhouette score | Ranges from $-1$ to $+1$; higher means better-separated clusters |
| Scaling | Always standardize before K-means |

### Where to Go Next

- **Hierarchical clustering**: build a tree of clusters without fixing $k$ in advance.
- **DBSCAN**: find clusters of any shape and label outliers as noise.
- **PCA**: reduce many features to two or three before plotting clusters (`../PCA/`).
- **Decision Trees**: compare with a supervised model on the same data in `../decision_tree/`.
