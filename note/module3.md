
***

# Các Thuật Toán Phân Cụm Nâng Cao (Advanced Clustering Algorithms)

## I. Hierarchical Agglomerative Clustering (Phân Cụm Phân Cấp Tích Tụ)

### Khái niệm

Hierarchical Agglomerative Clustering (HAC) là phương pháp phân cụm **từ dưới lên** (bottom-up), bắt đầu với mỗi điểm là một cụm riêng biệt, sau đó liên tục gộp các cụm gần nhau nhất cho đến khi đạt điều kiện dừng.

### Thuật toán

**Bước 1:** Khởi tạo - mỗi điểm dữ liệu $$ \mathbf{x}_i $$ là một cụm riêng

**Bước 2:** Tính ma trận khoảng cách giữa tất cả các cặp cụm

**Bước 3:** Tìm hai cụm gần nhau nhất theo tiêu chí linkage đã chọn

**Bước 4:** Gộp hai cụm đó thành một cụm mới

**Bước 5:** Cập nhật ma trận khoảng cách

**Bước 6:** Lặp lại bước 3-5 cho đến khi:

- Còn lại $ k $ cụm (số cụm mong muốn)
- Hoặc khoảng cách nhỏ nhất vượt ngưỡng $ \theta $


### Các loại Linkage (Tiêu chí gộp cụm)

#### 1. Single Linkage (Liên kết đơn)

Khoảng cách giữa hai cụm là khoảng cách **nhỏ nhất** giữa bất kỳ hai điểm thuộc hai cụm:

$$
d_{single}(C_i, C_j) = \min_{\mathbf{x} \in C_i, \mathbf{y} \in C_j} d(\mathbf{x}, \mathbf{y})
$$

**Ưu điểm:** Có thể phát hiện cụm có hình dạng phức tạp, không cầu

**Nhược điểm:** Nhạy cảm với nhiễu và outlier, dễ bị "chaining effect" (chuỗi dài)
#### 2. Complete Linkage (Liên kết hoàn chỉnh)

Khoảng cách giữa hai cụm là khoảng cách **lớn nhất** giữa hai điểm thuộc hai cụm:

$$
d_{complete}(C_i, C_j) = \max_{\mathbf{x} \in C_i, \mathbf{y} \in C_j} d(\mathbf{x}, \mathbf{y})
$$

**Ưu điểm:** Tạo ra các cụm chặt chẽ, xử lý nhiễu tốt hơn Single

**Nhược điểm:** Có thể chia các cụm lớn thành nhiều cụm nhỏ hơn

#### 3. Average Linkage (Liên kết trung bình)

Khoảng cách giữa hai cụm là **trung bình** khoảng cách giữa tất cả các cặp điểm:

$$
d_{average}(C_i, C_j) = \frac{1}{|C_i| \cdot |C_j|} \sum_{\mathbf{x} \in C_i} \sum_{\mathbf{y} \in C_j} d(\mathbf{x}, \mathbf{y})
$$

**Ưu điểm:** Cân bằng giữa Single và Complete, ổn định hơn

**Nhược điểm:** Chi phí tính toán cao hơn

#### 4. Ward's Linkage (Phương pháp Ward)

Gộp hai cụm sao cho tổng bình phương khoảng cách trong cụm (**inertia**) tăng ít nhất:

$$
d_{ward}(C_i, C_j) = \sum_{\mathbf{x} \in C_i \cup C_j} \|\mathbf{x} - \boldsymbol{\mu}_{i \cup j}\|^2 - \sum_{\mathbf{x} \in C_i} \|\mathbf{x} - \boldsymbol{\mu}_i\|^2 - \sum_{\mathbf{x} \in C_j} \|\mathbf{x} - \boldsymbol{\mu}_j\|^2
$$

Trong đó $ \boldsymbol{\mu}_i $ là centroid của cụm $ C_i $

Có thể đơn giản hóa thành:

$$
d_{ward}(C_i, C_j) = \frac{|C_i| \cdot |C_j|}{|C_i| + |C_j|} \|\boldsymbol{\mu}_i - \boldsymbol{\mu}_j\|^2
$$

**Ưu điểm:** Tạo cụm cân đối về kích thước, tương tự K-means

**Nhược điểm:** Giả định cụm hình cầu

### Dendrogram (Sơ đồ cây phân cấp)

Kết quả của HAC được biểu diễn bằng **dendrogram** - cây phân cấp cho thấy thứ tự gộp cụm. Người dùng có thể "cắt" cây ở độ cao phù hợp để có số cụm mong muốn.

### Code Python

```python
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

# Khởi tạo với Ward linkage
hac = AgglomerativeClustering(
    n_clusters=3,           # Số cụm
    linkage='ward',         # 'single', 'complete', 'average', 'ward'
    metric='euclidean'      # Loại khoảng cách
)

# Fit và dự đoán
labels = hac.fit_predict(X)

# Vẽ dendrogram
Z = linkage(X, method='ward')
plt.figure(figsize=(10, 6))
dendrogram(Z)
plt.title('Dendrogram - Hierarchical Clustering')
plt.xlabel('Chỉ số mẫu')
plt.ylabel('Khoảng cách')
plt.show()
```


***

## II. DBSCAN (Density-Based Spatial Clustering of Applications with Noise)

### Khái niệm

DBSCAN là thuật toán phân cụm dựa trên **mật độ**, có khả năng:

- Tự động xác định số cụm
- Phát hiện outlier/nhiễu
- Tìm các cụm có hình dạng bất kỳ


### Các khái niệm cơ bản

Thuật toán yêu cầu 2 tham số:

1. **Epsilon ($ \varepsilon $)**: Bán kính vùng lân cận
2. **MinPts**: Số điểm tối thiểu để tạo thành vùng mật độ cao

### Phân loại điểm

**Core Point (Điểm lõi):** Điểm $$ \mathbf{x} $$ là core point nếu:

$$
|N_\varepsilon(\mathbf{x})| \geq \text{MinPts}
$$

Trong đó $ N_\varepsilon(\mathbf{x}) = \{ \mathbf{y} : d(\mathbf{x}, \mathbf{y}) \leq \varepsilon \} $ là tập các điểm trong bán kính \$ \varepsilon \$

**Border Point (Điểm biên):** Không phải core point nhưng nằm trong vùng lân cận của một core point

**Noise Point (Điểm nhiễu):** Không phải core point và không nằm trong vùng lân cận của bất kỳ core point nào

### Thuật toán

**Bước 1:** Chọn một điểm chưa được duyệt $ \mathbf{x} $

**Bước 2:** Tìm tất cả điểm trong bán kính $ \varepsilon $:

$$
N_\varepsilon(\mathbf{x}) = \{ \mathbf{y} \in X : d(\mathbf{x}, \mathbf{y}) \leq \varepsilon \}
$$

**Bước 3:**

- Nếu $ |N_\varepsilon(\mathbf{x})| \geq MinPts $: $ \mathbf{x} $ là core point → tạo cụm mới hoặc mở rộng cụm hiện có
- Ngược lại: đánh dấu tạm thời là noise

**Bước 4:** Với mỗi core point, mở rộng cụm bằng cách thêm tất cả các điểm **density-reachable**

**Bước 5:** Lặp lại cho đến khi tất cả điểm được duyệt

### Ưu và nhược điểm

**Ưu điểm:**

- Không cần chỉ định số cụm trước
- Phát hiện cụm có hình dạng bất kỳ
- Xử lý nhiễu tốt
- Chỉ cần 2 tham số

**Nhược điểm:**

- Khó chọn $ \varepsilon $ và MinPts phù hợp
- Không hiệu quả với dữ liệu nhiều chiều
- Khó xử lý các cụm có mật độ khác nhau
- Độ phức tạp $ O(n^2) $ trong trường hợp xấu


### Code Python

```python
from sklearn.cluster import DBSCAN

# Khởi tạo DBSCAN
dbscan = DBSCAN(
    eps=0.5,                # Epsilon - bán kính
    min_samples=5,          # MinPts
    metric='euclidean'      # Loại khoảng cách
)

# Fit và dự đoán
labels = dbscan.fit_predict(X)

# Số cụm (không tính noise có label = -1)
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print(f'Số cụm: {n_clusters}')
print(f'Số điểm nhiễu: {n_noise}')
```


***

## III. Mean Shift

### Khái niệm

Mean Shift là thuật toán phân cụm không tham số, tìm các **mode** (đỉnh mật độ) của hàm mật độ xác suất bằng cách dịch chuyển các điểm về phía trung bình có trọng số của vùng lân cận.

### Công thức Mean Shift

Với mỗi điểm $ \mathbf{x} $, tính trung bình có trọng số của các điểm trong cửa sổ bán kính $ h $:

$$
\mathbf{m}(\mathbf{x}) = \frac{\sum_{\mathbf{x}_i \in N_h(\mathbf{x})} K\left(\frac{\|\mathbf{x} - \mathbf{x}_i\|}{h}\right) \mathbf{x}_i}{\sum_{\mathbf{x}_i \in N_h(\mathbf{x})} K\left(\frac{\|\mathbf{x} - \mathbf{x}_i\|}{h}\right)}
$$

Trong đó:

- $ K(\cdot) $ là kernel function (thường dùng Gaussian)
- $ h $ là bandwidth (bán kính cửa sổ)
- $ N_h(\mathbf{x}) $ là tập các điểm trong bán kính $ h $


### Gaussian Kernel

$$
K(x) = \exp\left(-\frac{1}{2}x^2\right)
$$

### Thuật toán

**Bước 1:** Với mỗi điểm $ \mathbf{x}_i $, khởi tạo $ \mathbf{y}_i = \mathbf{x}_i $

**Bước 2:** Lặp cho đến khi hội tụ:

$$
\mathbf{y}_i^{(t+1)} = \mathbf{m}(\mathbf{y}_i^{(t)})
$$

**Bước 3:** Các điểm hội tụ về cùng một mode thuộc cùng một cụm

### Ưu và nhược điểm

**Ưu điểm:**

- Không cần chỉ định số cụm
- Phát hiện cụm có hình dạng bất kỳ
- Robust với outlier
- Chỉ 1 tham số chính (bandwidth $ h $)

**Nhược điểm:**

- Kết quả phụ thuộc nhiều vào $ h $
- Chậm với tập dữ liệu lớn ($ O(n^2) $)
- Chỉ hoạt động với Euclidean distance
- Thiên về cụm hình cầu


### Code Python

```python
from sklearn.cluster import MeanShift, estimate_bandwidth

# Ước lượng bandwidth tự động
bandwidth = estimate_bandwidth(X, quantile=0.2, n_samples=500)

# Khởi tạo Mean Shift
ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)

# Fit và dự đoán
labels = ms.fit_predict(X)
cluster_centers = ms.cluster_centers_

n_clusters = len(cluster_centers)
print(f'Số cụm: {n_clusters}')
```


***

## IV. So Sánh Các Thuật Toán Clustering

### Bảng so sánh chi tiết

| Thuật toán | Số cụm | Hình dạng cụm | Xử lý nhiễu | Độ phức tạp | Tham số chính |
| :-- | :-- | :-- | :-- | :-- | :-- |
| **K-means** | Phải chỉ định trước | Hình cầu | Kém | $ O(nkdi) $ | $ k $ (số cụm) |
| **Hierarchical** | Linh hoạt (cắt dendrogram) | Phụ thuộc linkage | Trung bình | $ O(n^2 \log n) $ | Linkage type, $ k $ |
| **DBSCAN** | Tự động | Bất kỳ | Rất tốt | $ O(n \log n) $ với index | $ \varepsilon $, MinPts |
| **Mean Shift** | Tự động | Thiên về hình cầu | Tốt | $ O(n^2) $ | Bandwidth $ h $ |

### Khi nào dùng thuật toán nào?

**K-means:**

- Biết trước số cụm
- Dữ liệu có cụm hình cầu, kích thước tương đương
- Cần tốc độ nhanh với dataset lớn
- Dữ liệu đã chuẩn hóa

**Hierarchical:**

- Muốn xem cấu trúc phân cấp của dữ liệu
- Cần xác định subgroup trong nhóm lớn
- Dataset nhỏ/trung bình (< 10,000 điểm)
- Muốn thử nhiều số cụm khác nhau

**DBSCAN:**

- Không biết số cụm trước
- Dữ liệu có cụm hình dạng phức tạp
- Có nhiều outlier cần loại bỏ
- Computer vision, phân tích không gian địa lý

**Mean Shift:**

- Không biết số cụm
- Cụm có mật độ không đều
- Object tracking, image segmentation
- Dataset nhỏ/trung bình


### Ví dụ tổng hợp

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift
import matplotlib.pyplot as plt

# Tạo dữ liệu hình trăng (non-convex)
X, _ = make_moons(n_samples=200, noise=0.05, random_state=42)

# Áp dụng các thuật toán
kmeans = KMeans(n_clusters=2, random_state=42)
hac = AgglomerativeClustering(n_clusters=2, linkage='ward')
dbscan = DBSCAN(eps=0.3, min_samples=5)
ms = MeanShift(bandwidth=0.5)

# Dự đoán
labels_km = kmeans.fit_predict(X)
labels_hac = hac.fit_predict(X)
labels_db = dbscan.fit_predict(X)
labels_ms = ms.fit_predict(X)

# Vẽ kết quả
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
algorithms = [
    ('K-means', labels_km),
    ('Hierarchical', labels_hac),
    ('DBSCAN', labels_db),
    ('Mean Shift', labels_ms)
]

for ax, (name, labels) in zip(axes.flatten(), algorithms):
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
    ax.set_title(name)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')

plt.tight_layout()
plt.show()
```


