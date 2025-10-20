

# Non-Negative Matrix Factorization (NMF)

## I. Giới Thiệu

### 1. Khái niệm

Non-Negative Matrix Factorization (NMF) - **Phân tích ma trận không âm** là kỹ thuật phân tích một ma trận không âm thành tích của hai ma trận không âm có số chiều thấp hơn.

Cho ma trận dữ liệu $ \mathbf{V} \in \mathbb{R}_+^{m \times n} $ (không âm), NMF tìm hai ma trận:

$$
\mathbf{V} \approx \mathbf{W} \mathbf{H}
$$

Trong đó:

- $ \mathbf{V} \in \mathbb{R}_+^{m \times n} $: ma trận dữ liệu gốc (không âm)
- $ \mathbf{W} \in \mathbb{R}_+^{m \times k} $: ma trận basis (cơ sở)
- $ \mathbf{H} \in \mathbb{R}_+^{k \times n} $: ma trận coefficients (hệ số)
- $ k \ll \min(m, n) $: số thành phần/features

**Ràng buộc quan trọng:** Tất cả các phần tử trong $ \mathbf{V} $, $ \mathbf{W} $, và $ \mathbf{H} $ đều **không âm** (≥ 0).

### 2. Ý nghĩa trực quan

Mỗi cột của $ \mathbf{V} $ (một điểm dữ liệu) được biểu diễn như **tổng có trọng số** của các cột của $ \mathbf{W} $:

$$
\mathbf{v}_j \approx \sum_{i=1}^k h_{ij} \mathbf{w}_i = \mathbf{W} \mathbf{h}_j
$$

**Tính chất cộng tính (Additive):** Mỗi thành phần đóng góp **dương** vào kết quả cuối cùng, dễ giải thích hơn PCA (có thể có giá trị âm).

***

## II. Công Thức Toán Học

### 1. Hàm mục tiêu

NMF giải bài toán tối ưu:

$$
\min_{\mathbf{W}, \mathbf{H}} D(\mathbf{V} || \mathbf{W}\mathbf{H}) \quad \text{s.t.} \quad \mathbf{W}, \mathbf{H} \geq 0
$$

### 2. Các hàm loss phổ biến

#### Frobenius Norm (Euclidean Distance)

$$
D_F(\mathbf{V} || \mathbf{W}\mathbf{H}) = \frac{1}{2} \|\mathbf{V} - \mathbf{W}\mathbf{H}\|_F^2 = \frac{1}{2} \sum_{i=1}^m \sum_{j=1}^n (V_{ij} - (\mathbf{W}\mathbf{H})_{ij})^2
$$

#### Kullback-Leibler Divergence

$$
D_{KL}(\mathbf{V} || \mathbf{W}\mathbf{H}) = \sum_{i=1}^m \sum_{j=1}^n \left[ V_{ij} \log \frac{V_{ij}}{(\mathbf{W}\mathbf{H})_{ij}} - V_{ij} + (\mathbf{W}\mathbf{H})_{ij} \right]
$$

**Ứng dụng:** KL divergence phù hợp với dữ liệu đếm (word counts, pixel values).

### 3. Multiplicative Update Rules

#### Với Frobenius norm

**Cập nhật $ \mathbf{H} $:**

$$
H_{ij} \leftarrow H_{ij} \frac{(\mathbf{W}^T \mathbf{V})_{ij}}{(\mathbf{W}^T \mathbf{W} \mathbf{H})_{ij}}
$$

**Cập nhật $ \mathbf{W} $:**

$$
W_{ij} \leftarrow W_{ij} \frac{(\mathbf{V} \mathbf{H}^T)_{ij}}{(\mathbf{W} \mathbf{H} \mathbf{H}^T)_{ij}}
$$

#### Với KL divergence

**Cập nhật $ \mathbf{H} $:**

$$
H_{ij} \leftarrow H_{ij} \frac{\sum_k W_{ki} V_{kj}/(\mathbf{W}\mathbf{H})_{kj}}{\sum_k W_{ki}}
$$

**Cập nhật $ \mathbf{W} $:**

$$
W_{ij} \leftarrow W_{ij} \frac{\sum_k H_{jk} V_{ik}/(\mathbf{W}\mathbf{H})_{ik}}{\sum_k H_{jk}}
$$

### 4. Tính chất hội tụ

**Định lý:** Với multiplicative update rules, hàm mục tiêu $ D(\mathbf{V} || \mathbf{W}\mathbf{H}) $ giảm đơn điệu sau mỗi iteration.

**Lưu ý:** Thuật toán hội tụ về **local minimum**, không đảm bảo global minimum (bài toán NP-hard).

***

## III. Thuật Toán NMF

### Thuật toán cơ bản

**Input:** Ma trận $ \mathbf{V} \in \mathbb{R}_+^{m \times n} $, số components $ k $

**Output:** Ma trận $ \mathbf{W} \in \mathbb{R}_+^{m \times k} $ và $ \mathbf{H} \in \mathbb{R}_+^{k \times n} $

**Bước 1:** Khởi tạo ngẫu nhiên $ \mathbf{W} $ và $ \mathbf{H} $ với giá trị không âm

**Bước 2:** Lặp cho đến khi hội tụ:

2.1. Cập nhật $ \mathbf{H} $:

$$
H_{ij} \leftarrow H_{ij} \frac{(\mathbf{W}^T \mathbf{V})_{ij}}{(\mathbf{W}^T \mathbf{W} \mathbf{H})_{ij}}
$$

2.2. Cập nhật $ \mathbf{W} $:

$$
W_{ij} \leftarrow W_{ij} \frac{(\mathbf{V} \mathbf{H}^T)_{ij}}{(\mathbf{W} \mathbf{H} \mathbf{H}^T)_{ij}}
$$

2.3. Kiểm tra điều kiện dừng:

$$
\|\mathbf{V} - \mathbf{W}\mathbf{H}\|_F < \epsilon \quad \text{hoặc số iterations đạt max}
$$

**Bước 3:** Trả về $ \mathbf{W} $ và $ \mathbf{H} $

### Khởi tạo (Initialization)

**Phương pháp khởi tạo ảnh hưởng lớn đến kết quả:**

1. **Random:** Khởi tạo ngẫu nhiên từ phân phối uniform
2. **NNDSVD:** Dựa trên SVD, cho kết quả tốt hơn
3. **Custom:** Dựa trên domain knowledge

***

## IV. So Sánh NMF vs PCA

### Bảng so sánh chi tiết

| Đặc điểm | PCA | NMF |
| :-- | :-- | :-- |
| **Ràng buộc giá trị** | Không | Không âm |
| **Components** | Trực giao | Không trực giao |
| **Tính chất** | Subtractive (cộng/trừ) | Additive (chỉ cộng) |
| **Giải thích** | Khó | Dễ (part-based) |
| **Ứng dụng** | Tổng quát | Dữ liệu không âm |
| **Dữ liệu phù hợp** | Bất kỳ | Images, text, audio |
| **Tính duy nhất** | Duy nhất | Không duy nhất |
| **Hội tụ** | Global optimum | Local optimum |

### Ví dụ minh họa

**PCA:** Một khuôn mặt = khuôn mặt trung bình + trọng số dương × eigenface1 + trọng số âm × eigenface2 + ...

**NMF:** Một khuôn mặt = trọng số1 × part1 (mắt) + trọng số2 × part2 (mũi) + trọng số3 × part3 (miệng) + ...

$ \Rightarrow $ NMF tạo ra **parts-based representation** dễ giải thích hơn.

***

## V. Ứng Dụng Thực Tế

### 1. Text Mining (Khai thác văn bản)

**Bài toán:** Phân tích topics trong tập tài liệu

**Ma trận $ \mathbf{V} $:** Term-document matrix

- Hàng: từ (10,000 từ)
- Cột: tài liệu (500 tài liệu)
- $ V_{ij} $: số lần từ $ i $ xuất hiện trong tài liệu $ j $

**Kết quả NMF với $ k = 10 $ topics:**

- $ \mathbf{W} $: 10,000 × 10 - mỗi cột là một topic (tập từ đặc trưng)
- $ \mathbf{H} $: 10 × 500 - mỗi cột cho biết tài liệu thuộc topics nào

**Ưu điểm:** Tự động phát hiện topics, từng từ chỉ đóng góp dương vào topic.

### 2. Image Processing (Xử lý ảnh)

**Ứng dụng:**

- Nhận diện khuôn mặt: Tách thành các parts (mắt, mũi, miệng)
- Nén ảnh: Giảm kích thước lưu trữ
- Denoising: Loại bỏ nhiễu
- Feature extraction: Trích xuất đặc trưng


### 3. Recommender Systems

**Bài toán:** Dự đoán rating của user cho item chưa xem

**Ma trận $ \mathbf{V} $:** User-item rating matrix

- $ \mathbf{W} $: User features (sở thích của users)
- $ \mathbf{H} $: Item features (đặc điểm của items)


### 4. Audio Source Separation

Tách âm thanh từ nhiều nguồn (nhạc cụ, giọng nói) trong một bản ghi âm.

***

## VI. Code Python - Thực Hành

### 1. Sử dụng Scikit-learn

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

# Ví dụ 1: Text topic modeling
# Load dữ liệu text
categories = ['sci.space', 'rec.sport.baseball', 'comp.graphics']
newsgroups = fetch_20newsgroups(subset='train', categories=categories, 
                                 remove=('headers', 'footers', 'quotes'))

# Chuyển thành term-document matrix
vectorizer = TfidfVectorizer(max_features=1000, max_df=0.5, min_df=5)
X = vectorizer.fit_transform(newsgroups.data)

print(f"Shape của term-document matrix: {X.shape}")

# Áp dụng NMF
n_topics = 5
nmf = NMF(
    n_components=n_topics,
    init='nndsvd',          # Phương pháp khởi tạo
    random_state=42,
    max_iter=500,
    alpha=0.1,              # Regularization (L1)
    l1_ratio=0.5            # Mix L1 và L2
)

W = nmf.fit_transform(X)     # Document-topic matrix (n_docs, n_topics)
H = nmf.components_          # Topic-word matrix (n_topics, n_words)

print(f"Shape của W: {W.shape}")
print(f"Shape của H: {H.shape}")
print(f"Reconstruction error: {nmf.reconstruction_err_:.2f}")

# Hiển thị top words cho mỗi topic
feature_names = vectorizer.get_feature_names_out()
n_top_words = 10

for topic_idx, topic in enumerate(H):
    top_words_idx = topic.argsort()[-n_top_words:][::-1]
    top_words = [feature_names[i] for i in top_words_idx]
    print(f"\nTopic {topic_idx + 1}: {', '.join(top_words)}")
```


### 2. Ví dụ: Nén và khôi phục ảnh

```python
from sklearn.decomposition import NMF
from PIL import Image

# Load ảnh grayscale
img = Image.open('image.jpg').convert('L')
img_array = np.array(img, dtype=float)

print(f"Kích thước ảnh gốc: {img_array.shape}")

# NMF yêu cầu giá trị không âm, normalize về [0, 1]
img_normalized = img_array / 255.0

# Áp dụng NMF với các mức nén khác nhau
n_components_list = [10, 25, 50, 100]

fig, axes = plt.subplots(1, len(n_components_list) + 1, figsize=(20, 4))

# Ảnh gốc
axes[^0].imshow(img_array, cmap='gray')
axes[^0].set_title('Original')
axes[^0].axis('off')

for idx, n_comp in enumerate(n_components_list):
    # NMF
    nmf = NMF(n_components=n_comp, init='nndsvd', random_state=42, max_iter=500)
    W = nmf.fit_transform(img_normalized)
    H = nmf.components_
    
    # Reconstruction
    img_reconstructed = W @ H
    img_reconstructed = np.clip(img_reconstructed * 255, 0, 255)
    
    # Tính sai số
    reconstruction_error = np.linalg.norm(img_normalized - W @ H)
    
    # Tỷ lệ nén
    original_size = img_array.shape[^0] * img_array.shape[^1]
    compressed_size = W.shape[^0] * W.shape[^1] + H.shape[^0] * H.shape[^1]
    compression_ratio = original_size / compressed_size
    
    # Hiển thị
    axes[idx + 1].imshow(img_reconstructed, cmap='gray')
    axes[idx + 1].set_title(f'n={n_comp}\nError: {reconstruction_error:.3f}\nRatio: {compression_ratio:.1f}x')
    axes[idx + 1].axis('off')

plt.tight_layout()
plt.show()
```


### 3. So sánh PCA vs NMF trực quan

```python
from sklearn.decomposition import PCA, NMF
from sklearn.datasets import fetch_olivetti_faces

# Load dữ liệu khuôn mặt
faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X = faces.data
n_samples, n_features = X.shape

print(f"Số ảnh: {n_samples}, Số pixels: {n_features}")

# Áp dụng PCA
n_components = 16
pca = PCA(n_components=n_components, random_state=42)
pca.fit(X)

# Áp dụng NMF
nmf = NMF(n_components=n_components, init='nndsvd', random_state=42, max_iter=500)
nmf.fit(X)

# Vẽ components
fig, axes = plt.subplots(2, n_components, figsize=(20, 4))

for i in range(n_components):
    # PCA components (eigenfaces)
    axes[0, i].imshow(pca.components_[i].reshape(64, 64), cmap='RdBu_r')
    axes[0, i].axis('off')
    if i == 0:
        axes[0, i].set_ylabel('PCA\n(Eigenfaces)', fontsize=12)
    
    # NMF components (parts)
    axes[1, i].imshow(nmf.components_[i].reshape(64, 64), cmap='hot')
    axes[1, i].axis('off')
    if i == 0:
        axes[1, i].set_ylabel('NMF\n(Parts)', fontsize=12)

plt.suptitle('PCA vs NMF Components', fontsize=16)
plt.tight_layout()
plt.show()
```


### 4. NMF với Sparse constraints

```python
# NMF với L1 regularization để tạo sparse representation
nmf_sparse = NMF(
    n_components=10,
    init='nndsvd',
    alpha=1.0,              # Regularization strength (càng lớn càng sparse)
    l1_ratio=1.0,           # 1.0 = L1 only, 0.0 = L2 only
    random_state=42
)

W_sparse = nmf_sparse.fit_transform(X)
H_sparse = nmf_sparse.components_

# Kiểm tra sparsity
sparsity_W = np.mean(W_sparse == 0)
sparsity_H = np.mean(H_sparse == 0)

print(f"Sparsity của W: {sparsity_W:.2%}")
print(f"Sparsity của H: {sparsity_H:.2%}")
```


***

## VII. Ưu và Nhược Điểm

### Ưu điểm

1. **Parts-based representation:** Dễ giải thích, mỗi component có ý nghĩa rõ ràng
2. **Additive nature:** Chỉ cộng các thành phần dương, trực quan hơn
3. **Tự nhiên với dữ liệu không âm:** Images, text, audio, ratings
4. **Không yêu cầu orthogonality:** Linh hoạt hơn PCA
5. **Sparse representation:** Có thể áp dụng regularization để tạo sparse features

### Nhược điểm

1. **Local optimum:** Không đảm bảo global optimum, phụ thuộc khởi tạo
2. **Non-unique solution:** Nhiều cặp $ (\mathbf{W}, \mathbf{H}) $ có thể cho cùng kết quả
3. **Chọn $ k $:** Khó xác định số components tối ưu
4. **Chậm với dữ liệu lớn:** Độ phức tạp cao hơn PCA
5. **Chỉ cho dữ liệu không âm:** Không áp dụng được cho dữ liệu có giá trị âm

***

## VIII. Tips và Best Practices

### 1. Khởi tạo

- **Dùng 'nndsvd'** thay vì 'random' để kết quả ổn định hơn
- Chạy nhiều lần với random seeds khác nhau, chọn kết quả tốt nhất

```python
best_error = float('inf')
best_model = None

for seed in range(10):
    nmf = NMF(n_components=10, init='random', random_state=seed)
    W = nmf.fit_transform(X)
    
    if nmf.reconstruction_err_ < best_error:
        best_error = nmf.reconstruction_err_
        best_model = nmf
```


### 2. Chọn số components $ k $

- Vẽ đồ thị reconstruction error vs $ k $
- Sử dụng domain knowledge
- Cross-validation nếu có labels

```python
errors = []
k_range = range(5, 51, 5)

for k in k_range:
    nmf = NMF(n_components=k, random_state=42)
    nmf.fit(X)
    errors.append(nmf.reconstruction_err_)

plt.plot(k_range, errors, 'o-')
plt.xlabel('Number of components')
plt.ylabel('Reconstruction error')
plt.title('Elbow plot for NMF')
plt.show()
```


### 3. Regularization

- Dùng $ \alpha $ (L1/L2 regularization) để tránh overfitting
- $ l1_ratio = 1.0 $: sparse features
- $ l1_ratio = 0.0 $: smooth features


### 4. Chuẩn hóa dữ liệu

- Normalize về  hoặc  cho ảnh[^10]
- Với text: TF-IDF thay vì raw counts có thể cho kết quả tốt hơn

***

## IX. Các Biến Thể của NMF

### 1. Sparse NMF

Thêm ràng buộc sparsity:

$$
\min_{\mathbf{W}, \mathbf{H}} \|\mathbf{V} - \mathbf{W}\mathbf{H}\|_F^2 + \alpha (\|\mathbf{W}\|_1 + \|\mathbf{H}\|_1)
$$

### 2. Semi-NMF

Cho phép $ \mathbf{W} $ có giá trị âm, chỉ $ \mathbf{H} \geq 0 $

### 3. Convex NMF

Thêm ràng buộc convex để đảm bảo tính unique

### 4. Online NMF

Xử lý dữ liệu streaming, cập nhật incremental

***

## X. Tổng Kết

NMF là công cụ mạnh mẽ cho dimensionality reduction với dữ liệu không âm. So với PCA:

- **Ưu điểm:** Dễ giải thích, parts-based, additive
- **Nhược điểm:** Local optimum, chỉ cho dữ liệu không âm, chậm hơn

**Khi nào dùng NMF:**

- Dữ liệu không âm (images, text, audio, ratings)
- Cần giải thích features
- Topic modeling, recommender systems
- Feature extraction với ý nghĩa rõ ràng

**Khi nào dùng PCA:**

- Dữ liệu bất kỳ (có thể âm)
- Cần tốc độ nhanh
- Cần global optimum
- Orthogonal components

