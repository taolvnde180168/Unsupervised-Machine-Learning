

## I. Applications of Clustering

### Lưu ý chung

Clustering là kỹ thuật unsupervised learning, không cần nhãn dữ liệu để huấn luyện. Các ứng dụng chính bao gồm phân loại email spam, phát hiện gian lận, phân khúc khách hàng, và nén ảnh.

**Điểm quan trọng**: Clustering khác với classification - clustering tìm cấu trúc ẩn trong dữ liệu chưa có nhãn, trong khi classification dự đoán nhãn cho dữ liệu mới dựa trên mô hình đã học.

***

## II. Clustering Fundamentals

### Khái niệm cơ bản

**Feature-Based Grouping**: Dữ liệu được nhóm dựa trên độ tương đồng về đặc trưng. Trong không gian $d$-chiều, mỗi điểm dữ liệu $\mathbf{x}_i$ là một vector $d$-chiều.

**Lưu ý**: Số lượng clusters $k$ cần được xác định trước khi chạy thuật toán, hoặc sử dụng các phương pháp như Elbow Method để tìm $k$ tối ưu.

***

## III. K-Means Algorithm - Công Thức Chi Tiết

### A. Hàm Mục Tiêu (Objective Function)

K-means tối thiểu hóa **Within-Cluster Sum of Squares (WCSS)**:

$$
\text{WCSS} = \sum_{i=1}^{k} \sum_{\mathbf{x} \in S_i} \|\mathbf{x} - \boldsymbol{\mu}_i\|^2
$$

Trong đó:

- $k$ = số lượng clusters
- $S_i$ = cluster thứ $i$
- $\mathbf{x}$ = điểm dữ liệu
- $\boldsymbol{\mu}_i$ = centroid của cluster $i$
- $\|\cdot\|$ = L2 norm (khoảng cách Euclidean)


### B. Centroid Calculation

Centroid của mỗi cluster được tính bằng trung bình của tất cả điểm trong cluster:

$$
\boldsymbol{\mu}_i = \frac{1}{|S_i|} \sum_{\mathbf{x} \in S_i} \mathbf{x}
$$

Trong đó $|S_i|$ là số lượng điểm trong cluster $S_i$.

### C. Euclidean Distance

Khoảng cách giữa điểm dữ liệu $\mathbf{x}$ và centroid $\boldsymbol{\mu}_j$:

$$
d(\mathbf{x}, \boldsymbol{\mu}_j) = \sqrt{\sum_{d=1}^{D} (x_d - \mu_{j,d})^2}
$$

Hoặc dạng bình phương (để tối ưu tính toán):

$$
d^2(\mathbf{x}, \boldsymbol{\mu}_j) = \sum_{d=1}^{D} (x_d - \mu_{j,d})^2
$$

Trong đó $D$ là số chiều của dữ liệu.

### D. Assignment Step

Gán mỗi điểm $\mathbf{x}_p$ vào cluster có centroid gần nhất:

$$
S_i^{(t)} = \left\{ \mathbf{x}_p : \|\mathbf{x}_p - \mathbf{m}_i^{(t)}\|^2 \leq \|\mathbf{x}_p - \mathbf{m}_j^{(t)}\|^2 \ \forall j, 1 \leq j \leq k \right\}
$$

Trong đó $t$ là iteration hiện tại.

### E. Update Step

Cập nhật centroid cho iteration tiếp theo:

$$
\mathbf{m}_i^{(t+1)} = \frac{1}{|S_i^{(t)}|} \sum_{\mathbf{x}_j \in S_i^{(t)}} \mathbf{x}_j
$$

**Lưu ý quan trọng**: WCSS giảm đơn điệu sau mỗi iteration, đảm bảo thuật toán hội tụ về một local minimum.

### F. Convergence Criteria

Thuật toán dừng khi:

1. Centroids không còn thay đổi: $\mathbf{m}_i^{(t+1)} = \mathbf{m}_i^{(t)}$ cho mọi $i$
2. Điểm dữ liệu không còn đổi cluster
3. WCSS thay đổi nhỏ hơn ngưỡng $\epsilon$: $|\text{WCSS}^{(t+1)} - \text{WCSS}^{(t)}| < \epsilon$
4. Đạt số iteration tối đa

**Lưu ý**: Convergence được đảm bảo nhưng không đảm bảo global optimum do tính NP-hard của bài toán.

***

## IV. K-Means Initialization

### A. Random Initialization (Standard)

**Vấn đề**: Có thể dẫn đến local optima kém nếu centroids ban đầu quá gần nhau.

### B. K-Means++ Algorithm

**Công thức xác suất chọn centroid tiếp theo**:

Xác suất điểm $\mathbf{x}$ được chọn làm centroid tiếp theo tỷ lệ với bình phương khoảng cách đến centroid gần nhất:

$$
P(\mathbf{x}) = \frac{D(\mathbf{x})^2}{\sum_{\mathbf{x}' \in X} D(\mathbf{x}')^2}
$$

Trong đó:

- $D(\mathbf{x})$ = khoảng cách từ $\mathbf{x}$ đến centroid gần nhất đã chọn
- $X$ = tập dữ liệu

**Thuật toán K-Means++**:

1. Chọn centroid đầu tiên $\mathbf{c}_1$ ngẫu nhiên từ dữ liệu
2. Với mỗi điểm $\mathbf{x}$ chưa được chọn, tính:

$$
D(\mathbf{x}) = \min_{j=1,...,i} \|\mathbf{x} - \mathbf{c}_j\|
$$
3. Chọn centroid tiếp theo với xác suất tỷ lệ với $D(\mathbf{x})^2$
4. Lặp lại bước 2-3 cho đến khi có đủ $k$ centroids

**Lợi ích**: K-means++ đảm bảo approximation ratio $O(\log k)$ so với optimal solution, trong khi random initialization có thể cho kết quả tùy ý kém.

***

## V. Selecting Number of Clusters (K)

### A. Inertia Formula

**Inertia** (tổng bình phương khoảng cách):

$$
\text{Inertia} = \sum_{i=1}^{n} \min_{\mathbf{c} \in \text{centroids}} \|\mathbf{x}_i - \mathbf{c}\|^2
$$

Trong đó $n$ là tổng số điểm dữ liệu.

**Lưu ý**: Inertia luôn giảm khi $k$ tăng. Khi $k = n$, inertia = 0 (mỗi điểm là một cluster).

### B. Distortion Formula

**Distortion** (trung bình bình phương khoảng cách):

$$
\text{Distortion} = \frac{1}{n} \sum_{i=1}^{n} \min_{\mathbf{c} \in \text{centroids}} \|\mathbf{x}_i - \mathbf{c}\|^2
$$

**Quan hệ**: $\text{Distortion} = \frac{\text{Inertia}}{n}$

**Lưu ý**: Distortion ổn định hơn inertia khi thêm dữ liệu vì nó normalized bởi $n$.

### C. Sum of Squared Errors (SSE)

Công thức tương đương:

$$
\text{SSE} = \sum_{i=1}^{k} \sum_{\mathbf{x}_j \in S_i} \|\mathbf{x}_j - \boldsymbol{\mu}_i\|^2
$$

**Lưu ý**: SSE = Inertia = WCSS (các thuật ngữ khác nhau cho cùng một metric).

### D. Between-Cluster Sum of Squares (BCSS)

$$
\text{BCSS} = \sum_{i=1}^{k} |S_i| \|\boldsymbol{\mu}_i - \boldsymbol{\mu}\|^2
$$

Trong đó $\boldsymbol{\mu}$ là mean tổng thể của toàn bộ dữ liệu.

**Quan hệ quan trọng**:

$$
\text{TSS} = \text{WCSS} + \text{BCSS}
$$

Trong đó TSS (Total Sum of Squares) là hằng số. Do đó, tối thiểu hóa WCSS tương đương với tối đa hóa BCSS.

***

## VI. Elbow Method - Phương Pháp Xác Định K Tối Ưu

### A. Công Thức và Quy Trình

**Bước 1**: Với mỗi giá trị $k \in \{1, 2, ..., K_{\max}\}$, fit K-means và tính:

$$
\text{WCSS}(k) = \sum_{i=1}^{k} \sum_{\mathbf{x} \in S_i} \|\mathbf{x} - \boldsymbol{\mu}_i\|^2
$$

**Bước 2**: Plot đồ thị $k$ vs $\text{WCSS}(k)$

**Bước 3**: Tìm "elbow point" - điểm mà tốc độ giảm của WCSS chậm lại đáng kể.

### B. Rate of Change (Tốc độ thay đổi)

Có thể tính đạo hàm rời rạc:

$$
\Delta_k = \text{WCSS}(k) - \text{WCSS}(k+1)
$$

Elbow point là nơi $\Delta_k$ giảm đáng kể.

### C. Lưu Ý Quan Trọng

1. **Subjectivity**: Elbow point không phải lúc nào cũng rõ ràng, có thể mơ hồ
2. **Multiple Elbows**: Đôi khi có nhiều "khuỷu tay", cần xem xét business context
3. **Uniform Data**: Với dữ liệu ngẫu nhiên đồng đều, WCSS giảm theo $\frac{1}{k}$, không có elbow rõ ràng
4. **Complementary Methods**: Nên kết hợp với Silhouette Score, Gap Statistic để xác nhận

***

## VII. Python Implementation - Công Thức Trong Code

### A. Scikit-learn KMeans

```python
from sklearn.cluster import KMeans

# Initialize với K-means++
kmeans = KMeans(
    n_clusters=k,           # Số clusters
    init='k-means++',       # Phương pháp khởi tạo
    n_init=10,             # Số lần chạy với các seed khác nhau
    max_iter=300,          # Số iteration tối đa
    random_state=42        # Reproducibility
)

# Fit model
kmeans.fit(X)

# Truy cập kết quả
labels = kmeans.labels_              # Cluster labels
centroids = kmeans.cluster_centers_   # Centroids
inertia = kmeans.inertia_            # WCSS value
```


### B. Elbow Method Implementation

```python
inertias = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)

# Plot
import matplotlib.pyplot as plt
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia (WCSS)')
plt.title('Elbow Method')
plt.show()
```


### C. Distance Calculation (Manual)

```python
import numpy as np

# Euclidean distance giữa hai điểm
def euclidean_distance(x, y):
    return np.sqrt(np.sum((x - y)**2))

# Distance từ một điểm đến tất cả centroids
def distances_to_centroids(point, centroids):
    return np.sqrt(((centroids - point)**2).sum(axis=1))

# Inertia calculation
def calculate_inertia(X, labels, centroids):
    inertia = 0
    for i in range(len(centroids)):
        cluster_points = X[labels == i]
        inertia += np.sum((cluster_points - centroids[i])**2)
    return inertia
```


***

## VIII. Lưu Ý Quan Trọng và Best Practices

### A. Về Initialization

1. **Luôn sử dụng K-means++** thay vì random initialization để đảm bảo kết quả tốt hơn
2. **Multiple runs**: Chạy thuật toán nhiều lần (n_init > 1) và chọn kết quả tốt nhất
3. **Seed control**: Sử dụng random_state để reproducibility

### B. Về Convergence

1. **Local minima**: K-means chỉ đảm bảo local optimum, không phải global
2. **Fast convergence**: Thường hội tụ nhanh trong vài chục iterations
3. **Early stopping**: Có thể dừng sớm nếu thay đổi < threshold

### C. Về Complexity

**Time complexity**: $O(n \cdot k \cdot d \cdot i)$

- $n$ = số điểm dữ liệu
- $k$ = số clusters
- $d$ = số dimensions
- $i$ = số iterations

**Space complexity**: $O(n \cdot d + k \cdot d)$

### D. Giới Hạn của K-Means

1. **Spherical clusters**: K-means giả định clusters có hình cầu và kích thước tương đương
2. **Sensitive to outliers**: Outliers ảnh hưởng lớn đến centroids
3. **Euclidean distance**: Chỉ hoạt động tốt với Euclidean distance
4. **Must specify k**: Cần biết số clusters trước
5. **Scale sensitive**: Cần standardize/normalize features trước khi clustering

### E. Khi Nào Sử Dụng K-Means

**Nên dùng khi**:

- Dữ liệu có clusters hình cầu, tách biệt rõ ràng
- Biết trước số clusters cần tìm
- Dataset lớn (K-means rất nhanh)
- Features là numerical và đã được normalized

**Không nên dùng khi**:

- Clusters có hình dạng phức tạp (non-convex)
- Clusters có kích thước hoặc density rất khác nhau
- Có nhiều outliers
- Data categorical (dùng K-modes thay thế)

***

## IX. Công Thức Đánh Giá Bổ Sung

### A. Silhouette Coefficient

Đo độ tách biệt giữa các clusters:

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}
$$

Trong đó:

- $a(i)$ = khoảng cách trung bình từ điểm $i$ đến các điểm khác trong cùng cluster
- $b(i)$ = khoảng cách trung bình từ điểm $i$ đến các điểm trong cluster gần nhất khác

Giá trị $s(i) \in [-1, 1]$:

- Gần 1: điểm được cluster tốt
- Gần 0: điểm nằm giữa hai clusters
- Âm: có thể bị assign sai cluster


### B. Davies-Bouldin Index

$$
\text{DB} = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(\mathbf{c}_i, \mathbf{c}_j)} \right)
$$

Trong đó:

- $\sigma_i$ = average distance của các điểm trong cluster $i$ đến centroid
- $d(\mathbf{c}_i, \mathbf{c}_j)$ = distance giữa centroids

Giá trị nhỏ hơn = clustering tốt hơn.

