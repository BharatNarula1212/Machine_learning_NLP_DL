# Hierarchical Clustering — Complete Guide

A beginner-friendly reference for **hierarchical clustering**: the idea of merging points step by step, the **dendrogram** that records those merges, how to choose the number of clusters from it, the linkage methods, a scikit-learn implementation on the Iris dataset, and a comparison with K-means. The language is simple, but the ideas are technical. It builds on `../K Means Clustering/` (for K-means and distances) and `../PCA/` (for reducing dimensions before plotting).

**The one idea to hold onto:** Hierarchical clustering starts with every point as its own cluster, then repeatedly merges the two closest clusters until everything is one cluster. The whole merge history is stored in a dendrogram, and cutting that tree at a chosen height gives the clusters.

> **Beginner tip:** A *dendrogram* is a tree diagram. Each merge is drawn as a horizontal bar, and the height of the bar shows how far apart the merged groups were. A *linkage* is the rule that defines the distance between two groups.

> **Source note:** The steps come from the video transcripts in this series. The scikit-learn details are checked against the latest documentation (version 1.10). The transcripts use the `affinity` parameter, which is now called `metric`. Where a transcript sentence is imprecise, the guide corrects it and says so.

---

## 1. The Goal of Hierarchical Clustering

Suppose the data forms three groups. Both K-means and hierarchical clustering can find three clusters. The difference is how they get there:

| | K-means | Hierarchical clustering |
|---|---|---|
| Needs $k$ first? | Yes | No. The tree is built first, and $k$ is chosen afterwards |
| Centroids? | Yes, one per cluster | No centroids. Clusters are groups of merged points |
| Output | Labels and centroids | Labels plus a dendrogram (the full merge history) |

**Remember:** *Hierarchical clustering builds a full family tree of merges, so you can look at many possible numbers of clusters from one run.*

> **In simple words:** K-means says "here are three centres, sort everyone around them." Hierarchical clustering says "let's keep joining the closest friends into bigger groups, and write down every join. Then you decide where to stop."

---

## 2. Two Types: Agglomerative and Divisive

- **Agglomerative** (bottom-up): start with every point as its own cluster, then merge the closest pairs until one cluster remains.
- **Divisive** (top-down): start with all points in one cluster, then split clusters until every point is alone.

Agglomerative means "combining," and divisive means "dividing." They are reverses of each other, so understanding one helps with the other.

> **Note:** scikit-learn's `AgglomerativeClustering` implements the agglomerative method. Divisive clustering is covered conceptually here, but it is not a built-in scikit-learn estimator.

**Remember:** *Agglomerative builds clusters up from single points. Divisive breaks one big cluster down.*

---

## 3. The Agglomerative Algorithm, Step by Step

1. **Start:** treat every point as its own cluster. With six points, you begin with six clusters.
2. **Merge:** find the two closest clusters and merge them into one.
3. **Repeat:** keep merging the two closest clusters, recalculating distances each time.
4. **Stop:** when only one cluster remains. (In practice, you stop earlier, at the number of clusters you choose.)

Every merge is recorded. The recording is the dendrogram.

### Worked example with six points

Use one-dimensional points $P_1 = 1$, $P_2 = 2$, $P_3 = 4$, $P_4 = 10$, $P_5 = 11$, $P_6 = 12$. Distances between clusters use the **single linkage** rule (the smallest distance between any two members).

| Merge | Clusters merged | Distance |
|---|---|---|
| 1 | $P_1$ and $P_2$ | $\lvert 2 - 1 \rvert = 1$ |
| 2 | $P_4$ and $P_5$ | $\lvert 11 - 10 \rvert = 1$ |
| 3 | $P_6$ joins cluster {4, 5} | $\lvert 12 - 11 \rvert = 1$ |
| 4 | $P_3$ and {1,2} | $\lvert 4 - 2 \rvert = 2$ |
| 5 | {1,2,3} and {4,5,6} | $\lvert 10 - 4 \rvert = 6$ |

Merges 1 to 3 have distance 1, so they happen first. Merge 4 happens at height 2, and the final merge happens at height 6. The large jump from 2 to 6 suggests that two clusters, {1, 2, 3} and {10, 11, 12}, are the natural answer.

**Remember:** *Merges with small distances happen first. A big jump in merge distance is a hint about the natural number of clusters.*

> **In simple words:** Friends who are close join first. Groups that are far apart join last, usually at a big height on the tree.

---

## 4. The Dendrogram

A **dendrogram** draws the merge history:

- each leaf at the bottom is one original point;
- each horizontal bar joins two clusters;
- the **height** of the bar is the distance at which they merged (the $y$-axis).

Reading it from top to bottom shows one big cluster at the top, which splits into smaller clusters further down.

```text
Height
  6 |                 ┌────────────┐
    |                 │            │
  2 |          ┌──────┘            └──────┐
    |          │                          │
  1 |      ┌───┴───┐                 ┌────┴────┐
    |      │   ┌───┴───┐         ┌───┴───┐  ┌──┴──┐
    |      1   2       4         10      11   12
```

The diagram is a sketch, not an exact plot. The key idea is that taller bars mean the merged groups were further apart.

**Remember:** *In a dendrogram, the height of each merge equals the distance between the two groups being joined.*

> **In simple words:** A dendrogram is a family tree of clusters. The taller a branch joins, the less alike the two groups were.

---

## 5. Choosing the Number of Clusters from a Dendrogram

To decide how many clusters you want, you cut the tree with a horizontal line at some height. The number of vertical lines the cut crosses equals the number of clusters.

- A **low** cut gives many small clusters.
- A **high** cut gives few large clusters.

### The longest-vertical-line rule

The video gives a simple rule of thumb:

1. Find the **longest vertical line** in the dendrogram.
2. Check that **no horizontal merge bar crosses it** in a way that would cut through it. (Here, "crossing" means the merge bar extends across the vertical line.)
3. Draw a horizontal cut through the middle of that vertical line.
4. Count how many branches the cut crosses. That is your $k$.

The idea is that a long vertical gap means a big jump in distance. Cutting inside the gap keeps tight clusters separated from loose ones.

> **In simple words:** Find the biggest gap between merges. Cut the tree inside that gap. The number of branches you cross is the number of clusters.

**Remember:** *Cut the dendrogram where the merge distance jumps the most. A larger gap means the clusters are more clearly separated.*

### Using a distance threshold instead

You can also set the cut as a distance directly. Choosing a threshold of 4 means "do not merge clusters whose distance is 4 or more." A lower threshold gives more clusters. A higher threshold gives fewer.

**Remember:** *The threshold and the number of clusters are two ways of saying the same cut.*

---

## 6. Linkage: How Distance Between Clusters Is Measured

Clusters contain several points, so we need a rule for the distance between two clusters. This rule is the **linkage**.

Let cluster $A$ and cluster $B$ be two groups of points.

| Linkage | Distance between clusters | Effect |
|---|---|---|
| `single` | Smallest distance between any point in $A$ and any point in $B$ | Can create long, chain-like clusters |
| `complete` | Largest distance between any point in $A$ and any point in $B$ | Creates compact clusters |
| `average` | Average of all pairwise distances between $A$ and $B$ | A middle ground |
| `ward` | Increase in total within-cluster variance if $A$ and $B$ merge | Usually gives round, balanced clusters (the default) |

For Ward linkage, the merge cost is:

$$\Delta(A, B) = \frac{n_A n_B}{n_A + n_B}\,\lVert \mu_A - \mu_B \rVert^2$$

where $n_A$ and $n_B$ are the sizes of the clusters and $\mu_A$, $\mu_B$ are their centroids. Ward merges the pair that increases the total variance the least.

> **Note:** `ward` works only with Euclidean distance. In the latest scikit-learn, the parameter `metric` controls distance, and `affinity` (used in the video) is no longer accepted.

**Remember:** *Linkage decides how far apart two clusters are. Ward is the default and a strong general choice.*

> **In simple words:** Linkage is the rule for measuring the gap between two groups. "Closest pair," "farthest pair," "average pair," and "least added messiness" are the four main rules.

---

## 7. Distance Measures

The **distance between points** is what starts the merging. The options are:

- **Euclidean**: straight-line distance. The default.
- **Manhattan** (`"l1"` or `"manhattan"`): grid (city-block) distance.
- **Cosine**: based on the angle between two vectors. Useful for text, movie genres, and other data where direction matters more than size.

Cosine similarity and cosine distance are:

$$\text{cos\_sim}(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert} \qquad d_{\text{cosine}}(a,b) = 1 - \text{cos\_sim}(a,b)$$

> **Example:** two movies described by genre-score vectors can have a high cosine similarity if they share the same genre mix, even if one has many more ratings than the other.

**Remember:** *Hierarchical clustering can use any distance that scikit-learn supports, including cosine. Ward linkage needs Euclidean.*

> **In simple words:** The distance tells you how different two points are. Cosine asks "do these point in the same direction?" rather than "are they the same size?"

---

## 8. Practical Hierarchical Clustering with scikit-learn

### Setup

```bash
pip install scikit-learn scipy matplotlib pandas
```

The dendrogram is drawn with **SciPy** (`scipy.cluster.hierarchy`). The clustering itself is done with **scikit-learn** (`AgglomerativeClustering`). The video's "Skype" is a typo for SciPy.

### Load and prepare the Iris data

The Iris dataset has four measurements for 150 flowers. It also has three species, which we keep only for comparison. Clustering does **not** use the species labels.

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)

X_scaled = StandardScaler().fit_transform(iris_df)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("Variance kept by 2 components:", pca.explained_variance_ratio_.sum())
```

> **Why scale?** Distances depend on the size of each feature. Standardizing ensures no single feature dominates the merges.

> **Why PCA?** Four features are hard to plot. PCA reduces them to two, so we can see the clusters. This follows the approach in `../PCA/`.

### Draw the dendrogram

The dendrogram is built from the linkage matrix. `method="ward"` matches the default linkage in scikit-learn.

```python
from scipy.cluster.hierarchy import dendrogram, linkage

Z = linkage(X_pca, method="ward")

plt.figure(figsize=(16, 7))
dendrogram(Z)
plt.title("Dendrogram (Ward linkage)")
plt.xlabel("Sample index")
plt.ylabel("Euclidean distance")
plt.show()
```

> **Note:** `linkage` is a SciPy function. It returns the merge history. `dendrogram` draws it.

Look for the longest vertical gap that no merge bar crosses. The number of branches a cut through that gap crosses is your suggested $k$.

### Fit the model with two clusters

```python
from sklearn.cluster import AgglomerativeClustering

model = AgglomerativeClustering(n_clusters=2, metric="euclidean", linkage="ward")
labels = model.fit_predict(X_pca)

print("Cluster sizes:", pd.Series(labels).value_counts().sort_index().to_dict())
```

- `n_clusters` is the number of clusters you want.
- `metric` is the distance. In older tutorials and the video, this was called `affinity`.
- `linkage` is the rule for merging clusters.

### Compare clusters with the true species

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=iris.target, cmap="viridis", edgecolor="k")
axes[0].set_title("True species (for reference only)")

axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="viridis", edgecolor="k")
axes[1].set_title("Agglomerative clusters (k = 2)")

plt.show()
```

> **Important:** Iris has **three** species, but the dendrogram suggests **two** clusters. Setosa separates clearly. Versicolor and virginica overlap, so a two-cluster cut is a reasonable reading of the dendrogram, not a perfect match with the species. Always compare the number of clusters with what the problem needs.

### Cut by distance threshold

Instead of choosing $k$ directly, you can set the cut height. Read the threshold from the dendrogram, for example in the middle of the largest gap. The value shown here is only an example:

```python
model_threshold = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=4.0,
    linkage="ward",
)
labels_threshold = model_threshold.fit_predict(X_pca)
print("Clusters found:", model_threshold.n_clusters_)
```

- `n_clusters` must be `None` when you use `distance_threshold`.
- The threshold must match the scale of the distances in your dendrogram.

### Use cosine distance

Ward linkage needs Euclidean distance, so for cosine distance use `average` or `complete`:

```python
model_cosine = AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average")
labels_cosine = model_cosine.fit_predict(X_scaled)
```

**Remember:** *Scale, reduce if needed, draw the dendrogram, cut at the largest gap, then fit the model with the chosen number of clusters.*

> **In simple words:** Look at the family tree, decide where to cut, and then ask the model to make exactly that many groups.

---

## 9. Hierarchical Clustering vs. K-Means

| Topic | K-means | Hierarchical clustering |
|---|---|---|
| Dataset size | Suited to large datasets | Best for small to medium datasets (the dendrogram becomes hard to read and the cost grows quickly) |
| Data types | Numerical data with a distance such as Euclidean | Any data where a distance can be defined, including cosine similarity for text or movie genres |
| Choosing $k$ | Elbow plot and silhouette score | Dendrogram cut or distance threshold |
| Centroids | Yes | No |
| Speed | Fast | Slower on large data |
| Result | Depends on initialization (run several times) | Deterministic for a given linkage and distance |

> **Correction to the transcript:** the video says K-means works only on numerical data. That is broadly true, because K-means needs a mean. Hierarchical clustering is more flexible, because it only needs a distance between points. The cosine example in the video is a good illustration.

**Remember:** *Use K-means for large numerical data. Use hierarchical clustering for smaller datasets, when you want the full merge history, or when you need a non-Euclidean distance.*

> **In simple words:** K-means is the quick worker for big piles of numbers. Hierarchical clustering is the careful builder for smaller piles or mixed kinds of data, and it shows you every step it took.

---

## 10. Advantages and Limitations

| Advantages | Limitations |
|---|---|
| No need to choose $k$ before running | Slow and memory-heavy on large datasets |
| The dendrogram shows the full structure | Once two clusters are merged, the decision cannot be undone |
| Works with many distance measures | The dendrogram is hard to read with many points |
| Deterministic results | Sensitive to outliers, especially with `single` linkage |

**Remember:** *Hierarchical clustering explains its decisions well, but it does not scale to very large datasets.*

---

## 11. Common Mistakes

| Mistake | Why it is a problem | Fix |
|---|---|---|
| Using `affinity=` | Removed in recent scikit-learn | Use `metric=` |
| Using `ward` with cosine | Ward only supports Euclidean | Use `average` or `complete` with cosine |
| Forgetting to scale | Large-scale features dominate the merges | Use `StandardScaler` first |
| Reading the dendrogram without a cut | You still need to choose a height | Cut at the largest gap |
| Using species labels for clustering | Clustering is unsupervised | Use only feature columns |
| Assuming dendrogram $k$ equals the true number of classes | The data may not separate that cleanly | Compare with domain knowledge and validation (for example, silhouette score) |

**Remember:** *Most problems come from the wrong linkage or distance, missing scaling, or treating the dendrogram cut as the only truth.*

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Hierarchical clustering | Builds a tree of merges; $k$ is chosen afterwards |
| Agglomerative | Bottom-up: start with single points and merge |
| Divisive | Top-down: start with one cluster and split (not built into scikit-learn) |
| Dendrogram | Tree diagram of merges; height is the merge distance |
| Cutting the dendrogram | Pick the largest vertical gap and cut through it |
| Linkage | Rule for distance between clusters: single, complete, average, or ward |
| Ward linkage | Merges the pair that adds the least total variance; default; Euclidean only |
| Cosine distance | $1 - $ cosine similarity; good for direction-based data |
| `AgglomerativeClustering` | scikit-learn estimator; use `metric=`, `linkage=`, `n_clusters=` |
| `linkage` and `dendrogram` | SciPy functions for drawing the tree |
| K-means vs hierarchical | K-means scales better; hierarchical is more flexible and explains itself |

### Where to Go Next

- **K-means clustering**: the centroid-based method in `../K Means Clustering/`.
- **DBSCAN**: density-based clustering that finds clusters of any shape and marks noise.
- **Silhouette score**: a way to check the quality of a clustering (see `../K Means Clustering/`).
- **PCA**: reducing features before clustering or plotting (`../PCA/`).
