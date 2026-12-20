# DBSCAN Clustering — Complete Guide

A beginner-friendly reference for **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise): how it finds clusters from crowded regions, the three point types (core, border, noise), the two parameters `eps` and `min_samples`, its advantages and disadvantages, and a scikit-learn implementation. The language is simple, but the ideas are technical. It builds on `../K Means Clustering/` (for distances and the silhouette score) and `../Hierarichal Clustering/` (for comparing clustering methods).

**The one idea to hold onto:** DBSCAN groups points that are packed closely together. A point in a dense area starts a cluster, and clusters grow through nearby dense points. Points that sit alone in sparse areas are labelled as **noise**, and you do not need to say how many clusters to find.

> **Beginner tip:** `eps` (epsilon) is a radius around a point. `min_samples` is how many points must be inside that radius (including the point itself) for the point to count as "dense."

> **Source note:** The concepts come from the video transcripts in this series, and the diagram ideas are from Wikipedia. The scikit-learn details are checked against the latest documentation (version 1.10). Where a transcript sentence is imprecise, the guide corrects it and says so.

---

## 1. Why DBSCAN?

K-means and hierarchical clustering work well for round, compact groups. They struggle with:

- **curved or non-linear shapes** (for example, two interlocking half-moons);
- **outliers**, which K-means forces into some cluster;
- **not knowing how many clusters there are**, since K-means needs $k$ in advance.

DBSCAN handles all three. It finds clusters by density, so the shape does not matter, it marks outliers as noise, and it decides the number of clusters itself.

> **Example:** in the video, one dataset has curved clusters. K-means cuts across the curves and mixes them. DBSCAN follows each curve, and the stray points are labelled as noise.

**Remember:** *DBSCAN finds dense regions of any shape and sets aside isolated points as noise.*

> **In simple words:** Dense crowds become clusters. Lonely people standing far away are noise. You never have to say "make three groups."

---

## 2. The Two Parameters

| Parameter | Meaning | Simple idea |
|---|---|---|
| `eps` (epsilon) | Radius of the neighbourhood around a point | How close is "close"? |
| `min_samples` | Minimum number of points needed inside that radius (including the point itself) | How crowded must it be to count as dense? |

In scikit-learn, the defaults are `eps=0.5` and `min_samples=5`. The transcript uses `min_samples=4` in its diagram, and `eps=0.3` for scaled data in the implementation.

> **Important:** `min_samples` **includes the point itself**. If `min_samples=4`, a point needs three other points within `eps` to be a core point.

> **Note on the transcript:** the video counts "points within the circle" without mentioning that the centre point counts too. The scikit-learn definition includes it, so the guide follows that.

**Remember:** *`eps` sets the size of the circle. `min_samples` sets how many points must be inside it.*

> **In simple words:** `eps` is the arm's length around each point. `min_samples` is how many people must be within arm's length for the spot to count as a crowd.

---

## 3. The Three Types of Points

Every point falls into one of three groups.

### Core point

A point is a **core point** if its `eps`-neighbourhood contains at least `min_samples` points (including itself).

Core points are the "heart" of a cluster. Every core point starts or extends a cluster.

### Border point

A **border point** is not a core point itself, but it lies within `eps` of a core point. It has fewer than `min_samples` neighbours, so it is on the edge of a crowd.

> **Correction to the transcript:** the video describes a border point mainly as having too few points in its circle. The full definition also requires that the point is **within `eps` of a core point**. A point with few neighbours that is far from every core point is noise, not a border point.

### Noise (outlier) point

A **noise point** is neither a core point nor a border point. No core point is within `eps` of it. It is labelled `-1` by scikit-learn.

| Point type | Enough neighbours? | Within `eps` of a core point? | Label |
|---|---|---|---|
| Core | Yes | (is itself core) | A cluster number |
| Border | No | Yes | A cluster number (of a nearby core point) |
| Noise | No | No | `-1` |

**Remember:** *Core points are dense. Border points are on the edge of a dense area. Noise points are alone.*

> **In simple words:** Core points are the middle of the crowd. Border points are people at the edge of the crowd who are still part of it. Noise points are people wandering far from every crowd.

---

## 4. How DBSCAN Builds Clusters, Step by Step

1. **Pick an unvisited point.** Look at all points within `eps` of it.
2. **Check density.** If it has at least `min_samples` points (including itself), it is a core point. Start a new cluster.
3. **Grow the cluster.** Add every neighbour of the core point to the cluster. If a neighbour is also a core point, repeat the check on it and keep growing.
4. **Handle the edges.** Points that are not core but are reachable from a core point become border points of that cluster.
5. **Label the rest as noise.** Any point not reached from a core point stays as `-1`.
6. **Repeat** with the next unvisited point until every point has been visited.

> **Density reachability:** a point is reachable from a core point if you can walk from core point to point through a chain of core points, each within `eps` of the next. This chain is how clusters grow.

**Remember:** *Clusters grow outward from core points, one neighbour at a time. Anything the growth cannot reach is noise.*

> **In simple words:** Find a crowded spot, and let the crowd spread to its neighbours as long as each newcomer is also in a crowded spot. Whoever is left behind is noise.

---

## 5. A Small Worked Example

Take eight one-dimensional points: $0, 1, 2, 3, 10, 11, 12, 30$. Use `eps = 1.5` and `min_samples = 3` (including the point itself).

Check each point's neighbourhood (all points within 1.5):

| Point | Points within 1.5 | Count (including itself) | Type |
|---|---|---|---|
| 0 | 0, 1 | 2 | Not core |
| 1 | 0, 1, 2 | 3 | Core |
| 2 | 1, 2, 3 | 3 | Core |
| 3 | 2, 3 | 2 | Not core |
| 10 | 10, 11, 12 | 3 | Core |
| 11 | 10, 11, 12 | 3 | Core |
| 12 | 10, 11, 12 | 3 | Core |
| 30 | 30 | 1 | Noise (no core point nearby) |

Clusters:

- **Cluster 0:** core points 1, 2, plus border points 0 and 3 (each is within 1.5 of a core point).
- **Cluster 1:** core points 10, 11, 12.
- **Noise:** point 30.

Point 0 has only two neighbours, so it is not core. It is still in cluster 0 because it is within `eps` of the core point 1.

**Remember:** *Count neighbours to find core points. Attach the non-core points that touch a core point. Everything else is noise.*

---

## 6. Choosing `eps` and `min_samples`

Both parameters matter a great deal:

- **Small `eps`** (or large `min_samples`): many points look sparse, so there are more noise points and smaller clusters.
- **Large `eps`** (or small `min_samples`): most points look dense, so clusters merge and there are fewer noise points.

Practical ways to choose them:

1. **Use domain knowledge.** The video notes that a domain expert can often suggest sensible values.
2. **Standardize the features** first, so that `eps` means the same thing in every direction.
3. **Try several values** and compare the results with the silhouette score (see Section 9).
4. **Check the scale of distances.** If you don't know the units, scaling is the simplest fix.

> **Common rule of thumb (not from the video):** a good starting `min_samples` is about twice the number of features (at least 4), and a good `eps` can be read from a k-distance plot. Treat these as starting points, not rules.

**Remember:** *Tune `eps` and `min_samples` together, and always standardize the features first.*

> **In simple words:** A bigger circle joins more people into one crowd. A stricter crowd rule means fewer people count as "in the crowd." You balance the two until the groups make sense.

---

## 7. Advantages of DBSCAN

| Advantage | What it means |
|---|---|
| No need to specify the number of clusters | The density decides how many clusters there are |
| Finds clusters of arbitrary shape | Curves, rings, and irregular blobs are all possible |
| Handles noise and outliers | Stray points are labelled `-1` instead of forced into a cluster |
| Needs only two parameters | `eps` and `min_samples` |
| Largely insensitive to point order | Shuffling rows gives almost the same clusters (border points are the exception) |

> **Note on the transcript:** the video mentions graph databases and R-tree indexing. These are about how DBSCAN can be implemented efficiently on large databases, not about the algorithm itself.

**Remember:** *DBSCAN is a strong choice when clusters have odd shapes or the data has outliers.*

> **In simple words:** DBSCAN doesn't need you to guess the number of groups, it follows shapes, and it lets you ignore the junk.

---

## 8. Disadvantages of DBSCAN

| Disadvantage | What it means | What to do |
|---|---|---|
| Not fully deterministic | A border point reachable from two clusters may join either one, depending on processing order | Accept small variations, or use core-point-based checks |
| Depends on the distance measure | Euclidean, Manhattan, and others can produce different clusters | Pick a measure that fits your data and compare |
| Struggles with varying density | One `eps` cannot fit both a dense and a sparse cluster | Consider HDBSCAN or OPTICS |
| Choosing `eps` can be difficult | The right radius depends on the scale of the features | Standardize and tune with a validation score |
| Memory can grow with large `eps` | Many neighbours must be stored | Use smaller `eps`, or a neighbour graph (see scikit-learn notes) |

> **Correction to the transcript:** the video says DBSCAN "cannot cluster data with larger differences in densities." This is correct for a single `eps`. Some clusters may be labelled noise while others are split. This is a known limit of DBSCAN, and HDBSCAN is designed to address it.

**Remember:** *DBSCAN assumes one density level. When your clusters have very different densities, choose a different method or tune carefully.*

> **In simple words:** DBSCAN uses one measuring cup for the whole dataset. If some crowds are packed tight and others are loose, one cup size does not fit both.

---

## 9. Practical DBSCAN with scikit-learn

### Setup

```bash
pip install scikit-learn matplotlib
```

### Create a non-linear dataset

`make_moons` creates two interleaving half-circles. The `noise` argument adds random spread to the points. It does not add separate outliers, but the spread lets DBSCAN show its strengths.

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

X, y_true = make_moons(n_samples=250, noise=0.05, random_state=42)

X_scaled = StandardScaler().fit_transform(X)
```

> **Why scale?** `eps` is a distance. Without scaling, one feature with large numbers can dominate the distance, and `eps` becomes hard to choose.

### Fit DBSCAN

```python
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.3, min_samples=5)
labels = db.fit_predict(X_scaled)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print("Clusters found:", n_clusters)
print("Noise points:", n_noise)
```

- `labels` holds the cluster number for each point.
- A label of `-1` means noise.
- `fit_predict` returns the labels for the training points.

> **Note:** DBSCAN has **no `predict` method** for new data. It assigns labels only to the points it was fitted on. To place a new point, you must refit the model on the combined data, or use a nearest-core-point rule in your own code.

### Plot the clusters

```python
plt.figure(figsize=(8, 6))

unique_labels = set(labels)
for label in unique_labels:
    mask = labels == label
    if label == -1:
        plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1], c="black", marker="x", label="Noise")
    else:
        plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1], label=f"Cluster {label}")

plt.legend()
plt.title("DBSCAN clusters (noise shown as black crosses)")
plt.show()
```

> **Colour note:** cluster numbers are arbitrary. Cluster 0 is not necessarily the same colour as the "true" first group in `y_true`. Compare the shapes, not the colour names.

### Try several values of `eps`

Silhouette scores are not defined for noise points, so exclude them and check that at least two clusters remain:

```python
from sklearn.metrics import silhouette_score

for eps in [0.1, 0.2, 0.3, 0.4, 0.5]:
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(X_scaled)
    mask = labels != -1
    n_clusters = len(set(labels[mask]))

    if n_clusters >= 2:
        score = silhouette_score(X_scaled[mask], labels[mask])
        print(f"eps = {eps}: clusters = {n_clusters}, silhouette = {score:.3f}")
    else:
        print(f"eps = {eps}: clusters = {n_clusters}, silhouette not defined")
```

> **Why exclude noise?** Noise points do not belong to any cluster, so including them in the silhouette score would mix two different ideas.

**Remember:** *Scale the features, fit DBSCAN with a sensible `eps` and `min_samples`, count clusters and noise, and compare settings with the silhouette score.*

> **In simple words:** Scale the data, let DBSCAN group the crowds, count how many groups and how many loners you get, and try a few circle sizes to see which one gives the cleanest answer.

---

## 10. DBSCAN vs. K-Means vs. Hierarchical Clustering

| Topic | K-means | Hierarchical | DBSCAN |
|---|---|---|---|
| Needs number of clusters | Yes | No (choose after the tree) | No |
| Cluster shape | Round, compact | Depends on linkage | Arbitrary |
| Outliers | Forced into clusters | Forced into clusters | Labelled as noise |
| Parameters | $k$, initialization | Linkage, distance, cut | `eps`, `min_samples` |
| Varying density | Handles moderately | Handles moderately | Struggles with one `eps` |
| New data | Yes, `predict` | Not directly | No `predict` in scikit-learn |
| Scale | Large datasets | Small to medium | Medium (memory grows with neighbours) |

**Remember:** *Use K-means for round groups, hierarchical clustering for a full merge history, and DBSCAN for odd shapes and noisy data.*

---

## 11. Common Mistakes

| Mistake | Why it is a problem | Fix |
|---|---|---|
| Forgetting to scale | `eps` means different things in different directions | Use `StandardScaler` first |
| Counting only the neighbours, not the point itself | Your core-point count will be off by one | Remember `min_samples` includes the point |
| Treating `-1` as a real cluster | Noise is not a cluster | Exclude `-1` when counting clusters or scoring |
| Expecting `predict` for new data | DBSCAN has no `predict` in scikit-learn | Refit on the combined data, or use a custom rule |
| Using one `eps` for very different densities | Dense clusters merge, sparse ones become noise | Try HDBSCAN or OPTICS |
| Comparing colours with `y_true` | Cluster numbers are arbitrary | Compare shapes or use a metric such as adjusted Rand index |

**Remember:** *Most DBSCAN problems come from scaling, from forgetting that noise is labelled `-1`, or from one `eps` that does not fit the whole dataset.*

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| DBSCAN | Density-based clustering that finds arbitrary shapes and labels noise |
| `eps` | The radius around a point |
| `min_samples` | Points needed within `eps` (including the point itself) to be core |
| Core point | Has at least `min_samples` neighbours; starts and grows clusters |
| Border point | Not core, but within `eps` of a core point; belongs to that cluster |
| Noise point | Not core and not near any core point; label `-1` |
| Density reachability | A cluster grows through chains of core points |
| No need for $k$ | The density decides the number of clusters |
| No `predict` | Labels only exist for the fitted points in scikit-learn |
| Scaling | Standardize first so `eps` is meaningful |
| Silhouette score | Exclude noise and check at least two clusters before scoring |

### Where to Go Next

- **K-means clustering**: centroid-based clustering in `../K Means Clustering/`.
- **Hierarchical clustering**: the merge tree in `../Hierarichal Clustering/`.
- **Silhouette score**: the validation method used in the K-means guide.
- **HDBSCAN and OPTICS**: variants that handle clusters of different densities (not covered in the videos).
