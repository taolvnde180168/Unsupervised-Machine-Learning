
# Giảm Chiều Dữ Liệu Phi Tuyến (Nonlinear Dimensionality Reduction)

## I. Giới Thiệu

### Hạn chế của PCA truyền thống

PCA chuẩn là phép biến đổi **tuyến tính**, không thể xử lý tốt dữ liệu có cấu trúc phi tuyến. Ví dụ:

- Dữ liệu nằm trên đường cong (manifold)
- Dữ liệu có dạng hình xoắn ốc, hình vành khuyên
- Quan hệ giữa các features là phi tuyến


### Các phương pháp phi tuyến

1. **Kernel PCA**: Ánh xạ dữ liệu lên không gian chiều cao hơn, sau đó áp dụng PCA
2. **Manifold Learning**: Bảo toàn cấu trúc hình học cục bộ
    - Multidimensional Scaling (MDS)
    - Isomap
    - t-SNE
    - UMAP

***

## II. Kernel Principal Component Analysis (Kernel PCA)

### 1. Ý tưởng cốt lõi

**Kernel Trick**: Thay vì tính toán trong không gian feature chiều cao $ \phi(\mathbf{x}) $, ta chỉ cần tính **kernel function**:

$$
k(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x})^T \phi(\mathbf{y})
$$

mà không cần biết $ \phi $ tường minh.

### 2. Các loại Kernel phổ biến

#### RBF (Gaussian) Kernel

$$
k(\mathbf{x}, \mathbf{y}) = \exp\left( -\frac{\|\mathbf{x} - \mathbf{y}\|^2}{2\sigma^2} \right)
$$

Tham số $ \sigma $: bandwidth, kiểm soát độ "mịn" của ánh xạ

#### Polynomial Kernel

$$
k(\mathbf{x}, \mathbf{y}) = (\mathbf{x}^T \mathbf{y} + c)^d
$$

Tham số $ d $: bậc polynomial, $ c $: hằng số

#### Sigmoid Kernel

$$
k(\mathbf{x}, \mathbf{y}) = \tanh(\alpha \mathbf{x}^T \mathbf{y} + c)
$$

#### Linear Kernel (PCA chuẩn)

$$
k(\mathbf{x}, \mathbf{y}) = \mathbf{x}^T \mathbf{y}
$$

### 3. Thuật toán Kernel PCA

Cho tập dữ liệu $ \{\mathbf{x}_1, \mathbf{x}_2, ···, \mathbf{x}_N\} $

**Bước 1:** Xây dựng ma trận kernel

$$
\mathbf{K} \in \mathbb{R}^{N \times N}, \quad K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)
$$

**Bước 2:** Centering ma trận kernel

Vì dữ liệu trong feature space cần có mean = 0:

$$
\tilde{\mathbf{K}} = \mathbf{K} - \mathbf{1}_N \mathbf{K} - \mathbf{K} \mathbf{1}_N + \mathbf{1}_N \mathbf{K} \mathbf{1}_N
$$

Trong đó $ \mathbf{1}_N $ là ma trận $ N \times N $ với mọi phần tử bằng $ \frac{1}{N} $

Có thể viết đơn giản hơn:

$$
\tilde{K}_{ij} = K_{ij} - \frac{1}{N}\sum_{k=1}^N K_{ik} - \frac{1}{N}\sum_{k=1}^N K_{kj} + \frac{1}{N^2}\sum_{k,l=1}^N K_{kl}
$$

**Bước 3:** Eigenvalue decomposition

Giải bài toán trị riêng:

$$
\tilde{\mathbf{K}} \mathbf{a}_j = \lambda_j \mathbf{a}_j
$$

Sắp xếp: $ \lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_N \geq 0 $

**Bước 4:** Chuẩn hóa eigenvectors

Trong feature space, eigenvector phải có norm = 1:

$$
\mathbf{v}_j^T \mathbf{v}_j = 1
$$

Điều này tương đương với:

$$
\mathbf{a}_j^T \tilde{\mathbf{K}} \mathbf{a}_j = 1 \Rightarrow \lambda_j (\mathbf{a}_j^T \mathbf{a}_j) = 1
$$

Do đó:

$$
\mathbf{a}_j \leftarrow \frac{\mathbf{a}_j}{\sqrt{\lambda_j}}
$$

**Bước 5:** Chiếu dữ liệu mới

Với điểm mới $ \mathbf{x} $, tọa độ trên thành phần chính thứ $ j $ là:

$$
z_j = \mathbf{v}_j^T \phi(\mathbf{x}) = \sum_{i=1}^N a_{ji} k(\mathbf{x}, \mathbf{x}_i)
$$

### 4. So sánh PCA vs Kernel PCA

| Đặc điểm | PCA | Kernel PCA |
| :-- | :-- | :-- |
| **Phép biến đổi** | Tuyến tính | Phi tuyến |
| **Không gian làm việc** | Input space | Feature space |
| **Ma trận tính toán** | Covariance $ D \times D $ | Kernel $ N \times N $ |
| **Độ phức tạp** | $ O(D^2 N + D^3) $ | $ O(N^2 D + N^3) $ |
| **Phù hợp khi** | $ N \gg D $ | $ D \gg N $ |
| **Cấu trúc dữ liệu** | Tuyến tính | Phi tuyến |

### 5. Code Python - Kernel PCA

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import KernelPCA
from sklearn.datasets import make_circles

# Tạo dữ liệu phi tuyến (vòng tròn đồng tâm)
X, y = make_circles(n_samples=400, factor=0.3, noise=0.05, random_state=42)

# Áp dụng PCA chuẩn (sẽ thất bại)
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Áp dụng Kernel PCA với RBF kernel
kpca_rbf = KernelPCA(
    n_components=2, 
    kernel='rbf',
    gamma=10,  # 1/(2*sigma^2)
    fit_inverse_transform=True,
    random_state=42
)
X_kpca_rbf = kpca_rbf.fit_transform(X)

# Kernel PCA với Polynomial kernel
kpca_poly = KernelPCA(
    n_components=2,
    kernel='poly',
    degree=3,
    coef0=1,
    random_state=42
)
X_kpca_poly = kpca_poly.fit_transform(X)

# Vẽ kết quả so sánh
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# Dữ liệu gốc
axes[^0].scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
axes[^0].set_title('Dữ liệu gốc (2D)')
axes[^0].set_xlabel('Feature 1')
axes[^0].set_ylabel('Feature 2')

# PCA chuẩn
axes[^1].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
axes[^1].set_title('PCA tuyến tính')
axes[^1].set_xlabel('PC 1')
axes[^1].set_ylabel('PC 2')

# Kernel PCA - RBF
axes[^2].scatter(X_kpca_rbf[:, 0], X_kpca_rbf[:, 1], c=y, cmap='viridis')
axes[^2].set_title('Kernel PCA (RBF)')
axes[^2].set_xlabel('KPC 1')
axes[^2].set_ylabel('KPC 2')

# Kernel PCA - Polynomial
axes[^3].scatter(X_kpca_poly[:, 0], X_kpca_poly[:, 1], c=y, cmap='viridis')
axes[^3].set_title('Kernel PCA (Polynomial)')
axes[^3].set_xlabel('KPC 1')
axes[^3].set_ylabel('KPC 2')

plt.tight_layout()
plt.show()
```


### 6. Chọn tham số Kernel

#### RBF Kernel - chọn gamma

Gamma càng lớn → quyết định cục bộ hơn

```python
# Grid search để tìm gamma tốt
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ('kpca', KernelPCA(n_components=2, kernel='rbf')),
    ('classifier', LogisticRegression(random_state=42))
])

param_grid = {
    'kpca__gamma': np.logspace(-2, 2, 10)
}

grid_search = GridSearchCV(pipeline, param_grid, cv=5)
grid_search.fit(X, y)

print(f"Best gamma: {grid_search.best_params_['kpca__gamma']}")
```


***

## III. Multidimensional Scaling (MDS)

### 1. Khái niệm

MDS tìm cách biểu diễn dữ liệu trong không gian chiều thấp sao cho **khoảng cách giữa các điểm được bảo toàn** tốt nhất.

**Khác với PCA:** PCA tối đa hóa variance, MDS bảo toàn khoảng cách.

### 2. Các loại MDS

#### Classical MDS (Metric MDS)

Cho ma trận khoảng cách $ \mathbf{D} \in \mathbb{R}^{N \times N} $:

$$
D_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|
$$

Mục tiêu: Tìm $ \mathbf{Z} \in \mathbb{R}^{N \times K} $ sao cho:

$$
d_{ij} = \|\mathbf{z}_i - \mathbf{z}_j\| \approx D_{ij}
$$

**Hàm mục tiêu (Stress function):**

$$
\text{Stress} = \sqrt{\frac{\sum_{i<j} (d_{ij} - D_{ij})^2}{\sum_{i<j} D_{ij}^2}}
$$

#### Non-metric MDS

Chỉ bảo toàn **thứ tự** khoảng cách, không bảo toàn giá trị tuyệt đối.

### 3. Thuật toán Classical MDS

**Bước 1:** Tính ma trận khoảng cách bình phương

$$
\mathbf{D}^{(2)} \text{ với } D_{ij}^{(2)} = D_{ij}^2
$$

**Bước 2:** Tạo ma trận centering

$$
\mathbf{H} = \mathbf{I}_N - \frac{1}{N} \mathbf{1}_N \mathbf{1}_N^T
$$

**Bước 3:** Tính ma trận Gram

$$
\mathbf{B} = -\frac{1}{2} \mathbf{H} \mathbf{D}^{(2)} \mathbf{H}
$$

**Bước 4:** Eigenvalue decomposition

$$
\mathbf{B} = \mathbf{U} \mathbf{\Lambda} \mathbf{U}^T
$$

**Bước 5:** Tọa độ trong không gian K chiều

$$
\mathbf{Z} = \mathbf{U}_K \mathbf{\Lambda}_K^{1/2}
$$

Trong đó $ \mathbf{U}_K $ là $ K $ eigenvectors đầu tiên, $ \mathbf{\Lambda}_K $ là ma trận đường chéo với $ K $ eigenvalues lớn nhất.

### 4. Code Python - MDS

```python
from sklearn.manifold import MDS
from scipy.spatial.distance import pdist, squareform

# Tạo dữ liệu 3D
np.random.seed(42)
X_3d = np.random.randn(100, 3)

# Tính ma trận khoảng cách
distances = pdist(X_3d, metric='euclidean')
dist_matrix = squareform(distances)

# Classical MDS
mds_classic = MDS(
    n_components=2,
    metric=True,
    dissimilarity='precomputed',
    random_state=42
)
X_mds_classic = mds_classic.fit_transform(dist_matrix)

# Non-metric MDS
mds_nonmetric = MDS(
    n_components=2,
    metric=False,
    dissimilarity='precomputed',
    random_state=42
)
X_mds_nonmetric = mds_nonmetric.fit_transform(dist_matrix)

# Vẽ kết quả
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[^0].scatter(X_3d[:, 0], X_3d[:, 1], alpha=0.6)
axes[^0].set_title('Dữ liệu gốc (chiếu 2 chiều đầu)')

axes[^1].scatter(X_mds_classic[:, 0], X_mds_classic[:, 1], alpha=0.6)
axes[^1].set_title(f'Classical MDS\nStress: {mds_classic.stress_:.2f}')

axes[^2].scatter(X_mds_nonmetric[:, 0], X_mds_nonmetric[:, 1], alpha=0.6)
axes[^2].set_title(f'Non-metric MDS\nStress: {mds_nonmetric.stress_:.2f}')

plt.tight_layout()
plt.show()
```


***

## IV. Isomap

### 1. Ý tưởng

Isomap = Isometric Mapping, kết hợp giữa MDS và **geodesic distance** (khoảng cách đo trên manifold).

**Vấn đề với MDS:** Khoảng cách Euclidean không phù hợp với dữ liệu nằm trên manifold cong.

**Giải pháp Isomap:** Dùng khoảng cách geodesic (đường đi ngắn nhất trên manifold).

### 2. Thuật toán

**Bước 1:** Xây dựng đồ thị láng giềng (k-NN hoặc epsilon-ball)

**Bước 2:** Tính khoảng cách geodesic bằng **shortest path algorithm** (Dijkstra, Floyd-Warshall)

$$
D_{ij}^{(geodesic)} = \text{shortest path from } i \text{ to } j
$$

**Bước 3:** Áp dụng Classical MDS trên ma trận $ \mathbf{D}^{(geodesic)} $

### 3. Code Python

```python
from sklearn.manifold import Isomap

# Dữ liệu Swiss Roll (manifold 3D)
from sklearn.datasets import make_swiss_roll
X_swiss, color = make_swiss_roll(n_samples=1500, noise=0.1, random_state=42)

# Áp dụng Isomap
isomap = Isomap(
    n_neighbors=10,  # Số láng giềng
    n_components=2,
    metric='minkowski',
    p=2
)
X_isomap = isomap.fit_transform(X_swiss)

# So sánh với PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_swiss)

# Vẽ
fig = plt.figure(figsize=(15, 5))

ax1 = fig.add_subplot(131, projection='3d')
ax1.scatter(X_swiss[:, 0], X_swiss[:, 1], X_swiss[:, 2], c=color, cmap='viridis')
ax1.set_title('Dữ liệu Swiss Roll (3D)')

ax2 = fig.add_subplot(132)
ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=color, cmap='viridis')
ax2.set_title('PCA (thất bại)')

ax3 = fig.add_subplot(133)
ax3.scatter(X_isomap[:, 0], X_isomap[:, 1], c=color, cmap='viridis')
ax3.set_title('Isomap (thành công)')

plt.tight_layout()
plt.show()
```


***

## V. t-SNE (t-Distributed Stochastic Neighbor Embedding)

### 1. Ý tưởng

t-SNE tập trung vào **bảo toàn cấu trúc cục bộ** (local structure) bằng cách mô hình hóa xác suất láng giềng.

**Ứng dụng chính:** Trực quan hóa dữ liệu nhiều chiều xuống 2D/3D.

### 2. Công thức toán học

#### Xác suất láng giềng trong không gian gốc

$$
p_{j|i} = \frac{\exp(-\|\mathbf{x}_i - \mathbf{x}_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|\mathbf{x}_i - \mathbf{x}_k\|^2 / 2\sigma_i^2)}
$$

Symmetric version:

$$
p_{ij} = \frac{p_{j|i} + p_{i|j}}{2N}
$$

#### Xác suất láng giềng trong không gian chiều thấp

Dùng **t-distribution** (heavy tail):

$$
q_{ij} = \frac{(1 + \|\mathbf{z}_i - \mathbf{z}_j\|^2)^{-1}}{\sum_{k \neq l}(1 + \|\mathbf{z}_k - \mathbf{z}_l\|^2)^{-1}}
$$

#### Hàm mục tiêu (KL divergence)

$$
\text{KL}(P || Q) = \sum_i \sum_j p_{ij} \log \frac{p_{ij}}{q_{ij}}
$$

Tối ưu bằng **gradient descent**.

### 3. Code Python

```python
from sklearn.manifold import TSNE

# Load dữ liệu MNIST
from sklearn.datasets import load_digits
digits = load_digits()
X, y = digits.data, digits.target

# Áp dụng t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,      # Số láng giềng hiệu quả
    learning_rate=200,
    n_iter=1000,
    random_state=42
)
X_tsne = tsne.fit_transform(X)

# Vẽ kết quả
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='tab10', alpha=0.6)
plt.colorbar(scatter, label='Digit class')
plt.title('t-SNE visualization of MNIST digits')
plt.xlabel('t-SNE 1')
plt.ylabel('t-SNE 2')
plt.show()
```


### 4. Tham số quan trọng của t-SNE

**Perplexity:** Cân bằng giữa local và global structure

- Giá trị thấp (5-15): Tập trung vào cấu trúc cục bộ
- Giá trị cao (30-50): Quan tâm cấu trúc toàn cục hơn

**Learning rate:** Tốc độ học

- Quá thấp: Hội tụ chậm, dễ bị stuck
- Quá cao: Không ổn định

**Number of iterations:** Thường cần 1000-5000 iterations

***

## VI. So Sánh Tổng Quát

### Bảng so sánh các phương pháp

| Phương pháp | Tuyến tính? | Bảo toàn | Độ phức tạp | Ứng dụng chính |
| :-- | :-- | :-- | :-- | :-- |
| **PCA** | Có | Variance | $ O(D^2 N) $ | Giảm chiều tổng quát |
| **Kernel PCA** | Không | Variance (feature space) | $ O(N^2 D) $ | Dữ liệu phi tuyến |
| **MDS** | Có | Khoảng cách | $ O(N^3) $ | Trực quan hóa dissimilarity |
| **Isomap** | Không | Geodesic distance | $ O(N^2 \log N) $ | Manifold learning |
| **t-SNE** | Không | Cấu trúc cục bộ | $ O(N^2) $ | Trực quan hóa clustering |

### Khi nào dùng phương pháp nào?

**PCA:**

- Dữ liệu tuyến tính
- Cần tốc độ nhanh
- Cần inverse transform

**Kernel PCA:**

- Dữ liệu phi tuyến
- Quan tâm đến variance
- $ N $ không quá lớn

**MDS:**

- Có ma trận khoảng cách/dissimilarity
- Cần bảo toàn khoảng cách
- Trực quan hóa quan hệ giữa objects

**Isomap:**

- Dữ liệu nằm trên manifold
- Cần unfold manifold
- Swiss roll, S-curve,...

**t-SNE:**

- Trực quan hóa clustering
- Phân tích dữ liệu phức tạp (images, text)
- Chỉ cần 2D/3D visualization
- **Không dùng** cho dimensionality reduction trong machine learning pipeline

***

## VII. Ví Dụ Tổng Hợp

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import MDS, Isomap, TSNE

# Tạo dữ liệu Swiss Roll
X, color = make_swiss_roll(n_samples=1000, noise=0.1, random_state=42)

# Áp dụng các phương pháp
methods = {
    'PCA': PCA(n_components=2),
    'Kernel PCA (RBF)': KernelPCA(n_components=2, kernel='rbf', gamma=0.1),
    'MDS': MDS(n_components=2, random_state=42),
    'Isomap': Isomap(n_neighbors=10, n_components=2),
    't-SNE': TSNE(n_components=2, perplexity=30, random_state=42)
}

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

# Dữ liệu gốc
ax = fig.add_subplot(2, 3, 1, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, cmap='viridis')
ax.set_title('Original Swiss Roll (3D)')

# Áp dụng từng phương pháp
for idx, (name, method) in enumerate(methods.items(), start=1):
    X_transformed = method.fit_transform(X)
    
    axes[idx].scatter(X_transformed[:, 0], X_transformed[:, 1], 
                     c=color, cmap='viridis', alpha=0.6)
    axes[idx].set_title(name)
    axes[idx].set_xlabel('Component 1')
    axes[idx].set_ylabel('Component 2')

plt.tight_layout()
plt.show()
```


***

## VIII. Lưu Ý

### Kernel PCA

- Luôn chuẩn hóa dữ liệu trước
- Grid search để tìm tham số kernel tối ưu
- Chọn số components dựa trên explained variance


### MDS

- Thích hợp cho dữ liệu nhỏ (< 1000 samples)
- Nên dùng metric MDS nếu có distance matrix chính xác
- Kiểm tra stress value (< 0.1 là tốt)


### Isomap

- Chọn k-neighbors phù hợp (thường 5-15)
- Kiểm tra connectivity của graph
- Không tốt với dữ liệu có nhiều holes


### t-SNE

- **Không dùng** cho dimensionality reduction trong ML pipeline
- Chỉ dùng để trực quan hóa
- Perplexity thường 5-50
- Chạy nhiều lần với random seeds khác nhau
- Cẩn thận với việc giải thích khoảng cách giữa các cluster

