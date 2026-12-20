# PCA and Unsupervised Learning — Complete Guide

A beginner-friendly reference for **unsupervised learning**, the **curse of dimensionality**, **feature selection versus feature extraction**, and **Principal Component Analysis (PCA)**. It covers the geometry, the maths (projection, variance, covariance matrix, eigen decomposition), and a scikit-learn implementation. The language is simple, but the ideas are technical. It builds on the supervised models in `../logistic_regression/`, `../linear_regression_practice/`, and `../XgBoost ML/`.

**The one idea to hold onto:** PCA finds new directions in your data along which the spread (variance) is largest. Keeping only the first few directions lets you shrink many features into a few while keeping most of the information.

> **Beginner tip:** A *feature* (or *dimension*) is one column of data, such as house size or age. *Variance* measures how spread out values are. A *covariance matrix* shows how every pair of features moves together. An *eigenvector* is a direction that a matrix only stretches, and its *eigenvalue* says how much it stretches.

> **Source note:** The explanations come from the video transcripts in this series. The scikit-learn details are checked against the latest scikit-learn documentation (version 1.10). Where a transcript sentence is imprecise, the guide corrects it and says so.

---

## 1. Supervised vs. Unsupervised Learning

So far, every algorithm in this repository has been **supervised**. A supervised dataset has:

- **input features** (for example $f_1, f_2, f_3$), and
- one **output feature** (the target) that the model learns to predict.

Supervised learning solves two kinds of problems: **regression** (predict a number) and **classification** (predict a category).

**Unsupervised learning** has no output feature. The goal is to find structure in the inputs themselves. The most common unsupervised task is **clustering**: grouping similar rows together.

> **Example — customer segmentation:** a shop has data on age, spending score, and salary, but no label saying which customers will buy. A clustering algorithm groups customers with similar behaviour. The shop can then give a 15% discount to regular buyers and 20% to occasional buyers when a new product launches.

The unsupervised topics in the series are:

| Topic | What it does |
|---|---|
| K-means clustering | Splits data into $k$ groups around cluster centres |
| Hierarchical clustering | Builds a tree of clusters, merging or splitting step by step |
| DBSCAN | Finds clusters of dense points and marks sparse points as noise |
| Silhouette score | Measures how well each point fits its own cluster |
| PCA (this guide) | Reduces the number of features while keeping most of the variance |

**Remember:** *Supervised learning predicts a known target. Unsupervised learning looks for structure without a target.*

> **In simple words:** Supervised learning is "here are the answers, learn the pattern." Unsupervised learning is "here is the data, find the natural groups or the main patterns yourself."

---

## 2. The Curse of Dimensionality

**Dimensions** are simply **features**. A dataset with 500 features is a 500-dimensional dataset.

Imagine training several models on a house-price dataset with 500 features:

| Model | Features used | Typical result |
|---|---|---|
| M1 | 3 most important (size, bedrooms, bathrooms) | Good accuracy |
| M2 | 6 features | Accuracy goes up |
| M3 | 9 or 15 features | Accuracy may still go up |
| M4 | 50 features | Accuracy starts to fall |
| M5 | 100 features | Falls further |
| M6 | All 500 features | Falls the most |

At first, extra useful features help. Later, many features are weak or useless. The model still tries to learn from them, so it fits noise, overfits, and performs worse. Two problems appear:

1. **Overfitting:** the model learns random details of the training data.
2. **Computation:** every extra dimension adds work, so training is slower.

> **Example:** a house-price expert is asked for a price. Given the location, the answer is a rough range. Add "3-bedroom," "near a beach," "near a celebrity's house," "many grocery shops," and "number of schools nearby," and the expert gets confused. Too many weak details make the estimate worse, not better.

This is the **curse of dimensionality**: as the number of features grows, data becomes sparse, distances become less meaningful, and models become harder to train well.

There are two main ways to fight it:

- **Feature selection:** keep a subset of the original features and drop the rest.
- **Feature extraction:** build new features from the original ones. PCA is the most common example.

**Remember:** *More features are not always better. Reducing dimensions can improve accuracy, speed, and your ability to visualize the data.*

> **In simple words:** When you give a model too many weak clues, it gets lost in the noise. Removing or combining the clues can help it focus on what matters.

---

## 3. Why Reduce Dimensions?

There are three main reasons, and they are useful in interviews:

1. **Prevent the curse of dimensionality** and overfitting.
2. **Improve model performance and training time** by working with fewer features.
3. **Visualize the data.** Humans can see only 1D, 2D, or 3D plots. A 100-feature dataset can be reduced to 2 or 3 components for a plot.

**Remember:** *Dimensionality reduction helps with overfitting, speed, and visualization.*

> **In simple words:** Fewer, better features make the model faster, less confused, and easier to look at.

---

## 4. Feature Selection vs. Feature Extraction

### Feature selection: keep some original features

Feature selection chooses a subset of the original features and drops the rest. To decide, we measure how strongly each feature relates to the target.

**Covariance** measures how two features move together:

$$\text{Cov}(x, y) = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})$$

- **Positive** covariance: when $x$ goes up, $y$ tends to go up.
- **Negative** covariance: when $x$ goes up, $y$ tends to go down.
- **Near zero:** no clear linear relationship.

The divisor is $n-1$ because we are working with a sample, not the full population.

Covariance depends on the units, so it can be any size. **Pearson correlation** rescales covariance to the range $-1$ to $+1$:

$$r = \frac{\text{Cov}(x,y)}{s_x \, s_y}$$

- $r$ close to $+1$: strong positive linear relationship.
- $r$ close to $-1$: strong negative linear relationship.
- $r$ close to $0$: little linear relationship.

The video also mentions **Spearman rank correlation**, which uses the ranks of the values instead of the values themselves. It works better when the relationship is monotonic but not straight.

> **Example:** in a housing dataset, house size has a strong positive correlation with price, so keep it. Fountain size has a correlation near zero with price, so it can be dropped.

### Feature extraction: create new features

Sometimes every feature matters. In the video's example, house size and number of rooms both matter, and dropping either one loses information. Feature extraction creates new features that combine the originals.

> **Example:** from `room_size` and `number_of_rooms`, we derive a new feature that captures most of the same information. A domain expert given only the new feature can still estimate the price, though a little accuracy is lost.

PCA is a feature extraction method. Its new features are called **principal components**.

| | Feature selection | Feature extraction (PCA) |
|---|---|---|
| What it keeps | Some original features | New combinations of the original features |
| Interpretability | Easy: the feature names stay the same | Harder: each component mixes the original features |
| Information | Dropped features are lost completely | Most variance is kept in fewer components |

**Remember:** *Feature selection keeps or drops original columns. Feature extraction builds new columns from the old ones.*

> **In simple words:** Selection is choosing the best ingredients from your shelf. Extraction is blending several ingredients into a new one that carries most of their flavour.

---

## 5. The Geometric Intuition of PCA

Take two features: **house size** and **number of rooms**. Plot each house as a point. The points usually form a tilted cloud, because bigger houses tend to have more rooms.

We want to reduce the 2D cloud to 1D.

### Option A: project onto the x-axis

The simplest method is to drop one axis and keep the other. Projecting every point onto the house-size axis keeps the size information but throws away the spread in the room-count direction. A lot of variance is lost.

### Option B: rotate the axes first

PCA finds a **new axis** that runs along the direction where the data is most spread out. This is **principal component 1 (PC1)**. It creates a second axis, **PC2**, at right angles to PC1.

When we project the points onto PC1:

- PC1 keeps most of the spread, so most of the variance (information) is kept.
- The leftover spread along PC2 is small, so projecting onto PC1 loses very little.

### What PCA optimizes

PCA looks for directions that capture **maximum variance**:

- **PC1** captures the most variance.
- **PC2** captures the next most, and it is perpendicular to PC1.
- **PC3** (if there are three features) captures the next most, perpendicular to both.

To reduce from 2D to 1D, keep PC1. To reduce from 3D to 2D, keep PC1 and PC2.

**Remember:** *PCA rotates the coordinate system so the first axis lines up with the largest spread in the data.*

> **In simple words:** Imagine a long cloud of points on a table. PCA lays a stick along the longest direction of the cloud. That stick is PC1. Shadows cast onto the stick keep most of the cloud's shape.

---

## 6. The Maths of PCA

### Step 1 — projection

Let $\mathbf{p}_i$ be a data point and $\mathbf{u}$ be a **unit vector** (length 1) that defines a direction. The projection of the point onto that direction is the dot product:

$$p_i' = \mathbf{p}_i \cdot \mathbf{u}$$

Because $\|\mathbf{u}\| = 1$, the usual projection formula $\frac{\mathbf{p}_i \cdot \mathbf{u}}{\|\mathbf{u}\|}$ simplifies to the dot product. The result $p_i'$ is a single number: the signed distance from the origin along the direction $\mathbf{u}$.

> **Example:** with $\mathbf{p}=(3,4)$ and $\mathbf{u}=(1,0)$, the projection is $3$. The point's x-coordinate is kept, and its y-coordinate is ignored.

### Step 2 — variance of the projected points

After projecting all points onto $\mathbf{u}$, measure how spread out the projected values are:

$$\text{Var}(\mathbf{u}) = \frac{1}{n-1}\sum_{i=1}^{n}(p_i' - \bar{p}')^2$$

PCA's goal is to find the unit vector $\mathbf{u}$ that makes this variance as large as possible. This is the **cost function** of PCA: maximize the variance along $\mathbf{u}$.

Checking many directions by trial and error is slow. Eigen decomposition gives the answer directly.

### Step 3 — the covariance matrix

For data with features $x$ and $y$, the **covariance matrix** is:

$$\Sigma = \begin{bmatrix} \text{Var}(x) & \text{Cov}(x,y) \\ \text{Cov}(y,x) & \text{Var}(y) \end{bmatrix}$$

- The diagonal entries are the variances of each feature.
- The matrix is symmetric, so $\text{Cov}(x,y) = \text{Cov}(y,x)$.
- With $d$ features, the matrix is $d \times d$.

### Step 4 — eigen decomposition

An **eigenvector** $\mathbf{v}$ and **eigenvalue** $\lambda$ of the covariance matrix satisfy:

$$\Sigma \mathbf{v} = \lambda \mathbf{v}$$

This says: when $\Sigma$ is applied to $\mathbf{v}$, the result points in the same direction as $\mathbf{v}$, only stretched by $\lambda$.

PCA's key result is:

- The **eigenvectors** of the covariance matrix are the principal component directions.
- The **eigenvalue** of each eigenvector is the **variance** of the data along that direction.
- Sorting the eigenvalues from largest to smallest gives PC1, PC2, and so on.

> **Correction to the transcript:** The video sometimes says the eigenvalue is "the magnitude of the eigenvector." That is not quite right. Eigenvectors are scaled to length 1, so their length carries no information. The eigenvalue is the amount of variance along that direction.

### Worked example with clean numbers

Suppose the covariance matrix of two centred features is:

$$\Sigma = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$

Check the eigenvector $\mathbf{v}_1 = (1, 1)$:

$$\Sigma \mathbf{v}_1 = \begin{bmatrix} 2+1 \\ 1+2 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \end{bmatrix} = 3 \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

So $\lambda_1 = 3$ with direction $(1,1)$. Scaled to length 1, that direction is $\frac{1}{\sqrt{2}}(1,1)$.

Check the second eigenvector $\mathbf{v}_2 = (1, -1)$:

$$\Sigma \mathbf{v}_2 = \begin{bmatrix} 2-1 \\ 1-2 \end{bmatrix} = \begin{bmatrix} 1 \\ -1 \end{bmatrix} = 1 \begin{bmatrix} 1 \\ -1 \end{bmatrix}$$

So $\lambda_2 = 1$ with direction $\frac{1}{\sqrt{2}}(1,-1)$.

The explained variance ratios are:

$$\frac{3}{3+1} = 75\% \qquad \frac{1}{3+1} = 25\%$$

PC1 keeps **75%** of the total variance, so reducing the data to PC1 keeps most of the information.

**Remember:** *The top eigenvector of the covariance matrix is PC1. Its eigenvalue is the variance it keeps, and PCA's cost function is maximized by this choice.*

> **In simple words:** The covariance matrix describes how the data spreads. Its eigenvectors are the best directions to look along, and its eigenvalues tell you how much spread each direction holds.

---

## 7. The PCA Algorithm, Step by Step

1. **Standardize** each feature to mean 0 and standard deviation 1. Features on bigger scales would otherwise dominate.
2. **Compute the covariance matrix** of the standardized features.
3. **Compute eigenvalues and eigenvectors** of that matrix.
4. **Sort** the eigenvectors by eigenvalue, largest first.
5. **Keep the top $k$ eigenvectors** (principal components).
6. **Project** the data onto those components: $\text{Data}_{\text{new}} = \text{Data}_{\text{std}} \times W_k$, where $W_k$ holds the $k$ kept eigenvectors as columns.

In the video's 2D-to-1D example, you compute two eigenvalues, keep the one with the larger value, and project onto its eigenvector.

**Remember:** *Standardize, find the covariance matrix, get eigenvectors and eigenvalues, keep the top ones, then project.*

> **In simple words:** Level the features so they are fair, measure how they move together, find the main directions, keep the strongest ones, and rewrite each row in those new directions.

---

## 8. Practical PCA with scikit-learn

### Important points from the latest documentation

- **`PCA` does not scale the data.** It centres the data but leaves the scale alone. Always apply `StandardScaler` first when the features have different units.
- **`n_components`** sets how many components to keep. If you leave it as `None`, PCA keeps all components.
- **`explained_variance_ratio_`** shows the fraction of variance each component keeps. Its sum is 1.0 when you keep every component.
- **`random_state`** matters only for the `arpack` and `randomized` solvers. Setting it makes the results reproducible.

### Example: breast cancer dataset

The video uses this dataset. It has 569 samples, 30 numerical features, and a binary label (malignant or benign).

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)

# Step 1: standardize the features
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# Step 2: reduce 30 features to 2 principal components
pca = PCA(n_components=2, random_state=42)
data_pca = pca.fit_transform(scaled_data)

print("Original shape:", scaled_data.shape)
print("Reduced shape:", data_pca.shape)
print("Variance ratio per component:", pca.explained_variance_ratio_)
print("Total variance kept:", pca.explained_variance_ratio_.sum())

# Step 3: visualize the two components
plt.figure(figsize=(8, 6))
plt.scatter(data_pca[:, 0], data_pca[:, 1], c=cancer.target, cmap="plasma", edgecolor="k", alpha=0.7)
plt.xlabel("First principal component")
plt.ylabel("Second principal component")
plt.title("Breast cancer data reduced from 30 features to 2")
plt.colorbar(label="Target (0 = malignant, 1 = benign)")
plt.show()
```

> **Data leakage warning:** The video fits the scaler and PCA on the entire dataset. That is fine for exploration and visualization. If you use the reduced features to train a classifier, fit `StandardScaler` and `PCA` on the **training data only**, then transform the test data with those same fitted objects, as in other guides in this repository.

### Choosing how many components to keep

Keep all components once to see how the variance is spread out:

```python
pca_full = PCA(random_state=42)
pca_full.fit(scaled_data)

cumulative = pca_full.explained_variance_ratio_.cumsum()
print("Cumulative variance:", cumulative.round(3))
```

Then pick the smallest number of components that keeps a target share, such as 90% or 95% of the variance:

```python
import numpy as np

k_95 = np.argmax(cumulative >= 0.95) + 1
print("Components needed for 95% variance:", k_95)
```

For the breast cancer data, the first two components keep most of the class separation, which is why the scatter plot shows two clear groups.

### Three components

```python
pca_3 = PCA(n_components=3, random_state=42)
data_3d = pca_3.fit_transform(scaled_data)
print("Variance ratio:", pca_3.explained_variance_ratio_)
```

The first component always captures the most variance, and each later component captures less. This is the defining order of principal components.

**Remember:** *Scale first, fit PCA with `n_components`, read `explained_variance_ratio_`, and fit only on training data when the features will be used for prediction.*

> **In simple words:** Scale your features so they are fair. Ask PCA for a few new features, then check how much of the original information they keep. Visualize them to see whether the groups separate.

---

## 9. Common Mistakes

| Mistake | Why it is a problem | Fix |
|---|---|---|
| Skipping `StandardScaler` | Large-scale features dominate the components | Standardize first |
| Fitting PCA on the test set | Leaks test information into training | Fit on training data only |
| Reading eigenvalues as "magnitudes of eigenvectors" | Eigenvectors are unit length; the eigenvalue is the variance | Use the eigenvalue as variance |
| Expecting components to be original features | Each component mixes many features | Use `components_` to see the weights |
| Keeping too few components | Loses important information | Check `explained_variance_ratio_` and cumulative variance |

**Remember:** *PCA is a linear transformation. It is powerful, but it depends on scaling and it does not know about the target.*

---

## 10. Advantages and Limitations

| Advantages | Limitations |
|---|---|
| Reduces noise and redundancy | Components are harder to interpret |
| Speeds up training of later models | Only captures linear structure |
| Helps visualize high-dimensional data | Sensitive to feature scaling |
| Removes correlated features | Unsupervised: may keep variance that is unrelated to the target |

**Remember:** *PCA is a fast, reliable first step for reducing dimensions, but it is not always the best choice for every problem.*

> **In simple words:** PCA is great for making data simpler and easier to see. It does not know what you are trying to predict, so the directions it finds may not be the ones that matter most for your target.

---

## Summary Table

| Topic | One-line takeaway |
|---|---|
| Unsupervised learning | No target; the goal is to find structure such as clusters |
| Curse of dimensionality | Too many features cause overfitting, slower training, and confusion |
| Feature selection | Keep a subset of original features (covariance and correlation help) |
| Feature extraction | Build new features from old ones (PCA) |
| Covariance | Measures how two features move together; sign gives direction |
| Pearson correlation | Covariance scaled to between $-1$ and $+1$ |
| Principal component | A new axis along which the data's variance is largest |
| Projection | Dot product of a point with a unit vector |
| Covariance matrix | Holds variances on the diagonal and covariances off it |
| Eigenvector | Direction that a matrix only stretches; becomes a principal component |
| Eigenvalue | Variance captured along its eigenvector |
| Scaling | Always standardize before PCA |
| `explained_variance_ratio_` | The share of total variance each component keeps |

### Where to Go Next

- **K-means clustering**: the first unsupervised algorithm in the series.
- **Hierarchical clustering and DBSCAN**: other ways to group data.
- **Silhouette score**: a way to check how good the clusters are.
- **Logistic Regression**: classification metrics used with PCA-reduced features in `../logistic_regression/`.
- **Ridge, Lasso, and Elastic Net**: regularization for high-dimensional data in `../ridge_lasso_elasticnet/`.
