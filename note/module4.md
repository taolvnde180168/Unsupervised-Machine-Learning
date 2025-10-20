

# Giảm Chiều Dữ Liệu (Dimensionality Reduction)

## I. Tổng Quan

### 1. Curse of Dimensionality (Lời nguyền chiều dữ liệu)

Khi số lượng đặc trưng (features) tăng lên, dữ liệu trở nên thưa thớt trong không gian nhiều chiều, dẫn đến:

- Hiệu năng mô hình giảm
- Tăng khả năng overfitting
- Tăng số lượng outliers
- Khó trực quan hóa dữ liệu
- Tăng chi phí tính toán


### 2. Mục tiêu của Dimensionality Reduction

Giảm số chiều dữ liệu từ $ D $ xuống $ K $ (với $ K \ll D $) trong khi vẫn **giữ được thông tin quan trọng** nhất của dữ liệu gốc.

**Lợi ích:**

- Tăng tốc độ huấn luyện mô hình
- Giảm overfitting
- Dễ dàng trực quan hóa (2D, 3D)
- Tiết kiệm bộ nhớ
- Loại bỏ nhiễu

***

## II. Principal Component Analysis (PCA)

### 1. Ý tưởng cốt lõi

PCA tìm một **hệ cơ sở trực chuẩn mới** sao cho:

- Phương sai (variance) của dữ liệu theo các trục mới được **cực đại hóa**
- Các trục mới (principal components) **trực giao** với nhau
- Thông tin tập trung ở một vài thành phần đầu tiên


### 2. Công thức toán học

#### Ma trận dữ liệu

Cho ma trận dữ liệu $ \mathbf{X} \in \mathbb{R}^{D \times N} $:

- $ D $: số chiều (features)
- $ N $: số mẫu dữ liệu
- Mỗi cột là một điểm dữ liệu $ \mathbf{x}_i $


#### Bước 1: Chuẩn hóa dữ liệu (Centering)

Tính vector trung bình:

$$
\bar{\mathbf{x}} = \frac{1}{N} \sum_{n=1}^N \mathbf{x}_n
$$

Trừ mỗi điểm cho trung bình:

$$
\hat{\mathbf{x}}_n = \mathbf{x}_n - \bar{\mathbf{x}}, \quad n = 1, 2, \ldots, N
$$

Ma trận dữ liệu đã chuẩn hóa:

$$
\hat{\mathbf{X}} = [\hat{\mathbf{x}}_1, \hat{\mathbf{x}}_2, \ldots, \hat{\mathbf{x}}_N]
$$

#### Bước 2: Tính ma trận hiệp phương sai (Covariance Matrix)

$$
\mathbf{S} = \frac{1}{N} \hat{\mathbf{X}} \hat{\mathbf{X}}^T \in \mathbb{R}^{D \times D}
$$

Phần tử $ (i,j) $ của $ \mathbf{S} $:

$$
S_{ij} = \frac{1}{N} \sum_{n=1}^N (\hat{x}_{n,i})(\hat{x}_{n,j})
$$

**Tính chất:** $ \mathbf{S} $ là ma trận đối xứng, xác định dương (positive semi-definite)

#### Bước 3: Phân tích trị riêng (Eigenvalue Decomposition)

Tìm trị riêng $ \lambda_i $ và vector riêng $ \mathbf{u}_i $ của $ \mathbf{S} $:

$$
\mathbf{S} \mathbf{u}_i = \lambda_i \mathbf{u}_i
$$

với $ \|\mathbf{u}_i\| = 1 $ (vector riêng chuẩn hóa)

**Sắp xếp:** $ \lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_D \geq 0 $

#### Bước 4: Chọn K thành phần chính

Ma trận chiếu (projection matrix):

$$
\mathbf{U}_K = [\mathbf{u}_1, \mathbf{u}_2, \ldots, \mathbf{u}_K] \in \mathbb{R}^{D \times K}
$$

Các cột của $ \mathbf{U}_K $ tạo thành hệ trực chuẩn:

$$
\mathbf{U}_K^T \mathbf{U}_K = \mathbf{I}_K
$$

#### Bước 5: Chiếu dữ liệu xuống không gian mới

Dữ liệu trong không gian $ K $ chiều:

$$
\mathbf{Z} = \mathbf{U}_K^T \hat{\mathbf{X}} \in \mathbb{R}^{K \times N}
$$

Mỗi cột của $ \mathbf{Z} $ là:

$$
\mathbf{z}_n = \mathbf{U}_K^T \hat{\mathbf{x}}_n
$$

#### Bước 6: Khôi phục dữ liệu (Reconstruction)

Xấp xỉ dữ liệu gốc:

$$
\tilde{\mathbf{x}}_n = \mathbf{U}_K \mathbf{z}_n + \bar{\mathbf{x}}
$$

Hoặc cho toàn bộ ma trận:

$$
\tilde{\mathbf{X}} = \mathbf{U}_K \mathbf{Z} + \bar{\mathbf{x}} \mathbf{1}^T
$$

### 3. Chọn số chiều K

#### Phương pháp 1: Tỷ lệ phương sai giữ lại

Phương sai giữ lại khi giữ $ K $ thành phần:

$$
\text{Explained Variance Ratio} = \frac{\sum_{i=1}^K \lambda_i}{\sum_{i=1}^D \lambda_i}
$$

**Thông thường:** Chọn $ K $ sao cho giữ được 90-95% phương sai

#### Phương pháp 2: Scree Plot

Vẽ đồ thị trị riêng theo thứ tự. Chọn $ K $ tại "khuỷu tay" (elbow point).

#### Phương pháp 3: Kaiser Criterion

Chỉ giữ các thành phần có $ \lambda_i > 1 $ (khi dữ liệu đã chuẩn hóa)

### 4. Reconstruction Error (Sai số tái tạo)

Sai số L2:

$$
E = \|\mathbf{X} - \tilde{\mathbf{X}}\|_F^2 = \sum_{i=K+1}^D \lambda_i
$$

Trong đó $ \|\cdot\|_F $ là Frobenius norm

***

## III. Singular Value Decomposition (SVD)

### 1. Định nghĩa

Phân rách SVD của ma trận $ \hat{\mathbf{X}} \in \mathbb{R}^{D \times N} $:

$$
\hat{\mathbf{X}} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T
$$

Trong đó:

- $ \mathbf{U} \in \mathbb{R}^{D \times D} $: ma trận trực giao, các cột là **left singular vectors**
- $ \mathbf{\Sigma} \in \mathbb{R}^{D \times N} $: ma trận đường chéo chứa **singular values** $ \sigma_1 \geq \sigma_2 \geq \cdots \geq 0 $
- $ \mathbf{V} \in \mathbb{R}^{N \times N} $: ma trận trực giao, các cột là **right singular vectors**


### 2. Mối quan hệ giữa SVD và PCA

**Quan hệ trị riêng và singular value:**

$$
\lambda_i = \frac{\sigma_i^2}{N}
$$

**Principal components:** Các cột của $ \mathbf{U} $ chính là các vector riêng của $ \mathbf{S} = \frac{1}{N}\hat{\mathbf{X}}\hat{\mathbf{X}}^T $

### 3. PCA qua SVD (Truncated SVD)

Giữ $ K $ singular values lớn nhất:

$$
\hat{\mathbf{X}} \approx \mathbf{U}_K \mathbf{\Sigma}_K \mathbf{V}_K^T
$$

Dữ liệu giảm chiều:

$$
\mathbf{Z} = \mathbf{\Sigma}_K \mathbf{V}_K^T = \mathbf{U}_K^T \hat{\mathbf{X}}
$$

***

## IV. Code Python - Thực Hành PCA

### 1. Sử dụng Scikit-learn

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Tạo dữ liệu mẫu
np.random.seed(42)
X = np.random.randn(100, 50)  # 100 mẫu, 50 features

# Bước 1: Chuẩn hóa dữ liệu (quan trọng!)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Bước 2: Áp dụng PCA
pca = PCA(n_components=10)  # Giảm xuống 10 chiều
X_reduced = pca.fit_transform(X_scaled)

# Thông tin kết quả
print(f"Shape gốc: {X.shape}")
print(f"Shape sau PCA: {X_reduced.shape}")
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Tổng variance giữ lại: {pca.explained_variance_ratio_.sum():.2%}")

# Truy cập các thành phần
print(f"Principal components shape: {pca.components_.shape}")
print(f"Singular values: {pca.singular_values_}")
```


### 2. Chọn số chiều K tự động

```python
# Giữ 95% variance
pca_auto = PCA(n_components=0.95)
X_reduced_auto = pca_auto.fit_transform(X_scaled)
print(f"Số chiều tự động chọn: {pca_auto.n_components_}")

# Vẽ Scree Plot
pca_full = PCA()
pca_full.fit(X_scaled)

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(pca_full.explained_variance_ratio_) + 1),
         np.cumsum(pca_full.explained_variance_ratio_), 'bo-')
plt.axhline(y=0.95, color='r', linestyle='--', label='95% variance')
plt.xlabel('Số thành phần')
plt.ylabel('Tỷ lệ phương sai tích lũy')
plt.title('Scree Plot - Chọn số thành phần K')
plt.legend()
plt.grid(True)
plt.show()
```


### 3. Khôi phục dữ liệu

```python
# Reconstruction
X_reconstructed = pca.inverse_transform(X_reduced)

# Tính reconstruction error
reconstruction_error = np.mean((X_scaled - X_reconstructed) ** 2)
print(f"Reconstruction error (MSE): {reconstruction_error:.6f}")
```


### 4. PCA bằng tay (Manual Implementation)

```python
# Chuẩn hóa
X_mean = X.mean(axis=0)
X_centered = X - X_mean

# Ma trận hiệp phương sai
cov_matrix = np.cov(X_centered.T)

# Eigenvalue decomposition
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

# Sắp xếp theo eigenvalue giảm dần
idx = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Chọn K thành phần
K = 10
U_K = eigenvectors[:, :K]

# Chiếu dữ liệu
Z = X_centered @ U_K

# Khôi phục
X_reconstructed = Z @ U_K.T + X_mean

print(f"Shape Z: {Z.shape}")
print(f"Eigenvalues (top 5): {eigenvalues[:5]}")
```


***

## V. Ứng Dụng: Nén Ảnh Bằng PCA

### Code hoàn chỉnh

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from PIL import Image

# Load ảnh
img = Image.open('image.jpg').convert('L')  # Grayscale
img_array = np.array(img, dtype=float)

print(f"Kích thước ảnh gốc: {img_array.shape}")
print(f"Số pixels: {img_array.size}")

# Chia ảnh thành các patches 12x12
patch_size = 12
height, width = img_array.shape

# Tạo patches
patches = []
for i in range(0, height - patch_size + 1, patch_size):
    for j in range(0, width - patch_size + 1, patch_size):
        patch = img_array[i:i+patch_size, j:j+patch_size]
        patches.append(patch.flatten())  # Flatten thành vector 144 chiều

X = np.array(patches)  # Shape: (n_patches, 144)
print(f"Số patches: {X.shape[^0]}")
print(f"Số chiều mỗi patch: {X.shape[^1]}")

# Áp dụng PCA với các mức nén khác nhau
n_components_list = [4, 16, 36, 64, 144]

fig, axes = plt.subplots(1, len(n_components_list) + 1, figsize=(18, 4))

# Ảnh gốc
axes[^0].imshow(img_array, cmap='gray')
axes[^0].set_title('Original')
axes[^0].axis('off')

for idx, n_comp in enumerate(n_components_list):
    # PCA
    pca = PCA(n_components=n_comp)
    X_reduced = pca.fit_transform(X)
    X_reconstructed = pca.inverse_transform(X_reduced)
    
    # Tái tạo ảnh
    img_reconstructed = np.zeros_like(img_array)
    patch_idx = 0
    
    for i in range(0, height - patch_size + 1, patch_size):
        for j in range(0, width - patch_size + 1, patch_size):
            patch = X_reconstructed[patch_idx].reshape(patch_size, patch_size)
            img_reconstructed[i:i+patch_size, j:j+patch_size] = patch
            patch_idx += 1
    
    # Tính L2 error
    l2_error = np.linalg.norm(img_array - img_reconstructed)
    variance_retained = pca.explained_variance_ratio_.sum()
    
    # Hiển thị
    axes[idx + 1].imshow(img_reconstructed, cmap='gray')
    axes[idx + 1].set_title(f'n={n_comp}\nVariance: {variance_retained:.1%}\nL2: {l2_error:.0f}')
    axes[idx + 1].axis('off')

plt.tight_layout()
plt.show()

# Tỷ lệ nén
compression_ratio = 144 / 4  # Ví dụ với 4 components
print(f"Tỷ lệ nén: {compression_ratio:.1f}x")
```


### Kết quả quan sát

- **n=4 components:** Ảnh mờ nhưng vẫn nhận diện được đối tượng chính
- **n=16:** Cải thiện rõ ràng, chi tiết tốt hơn
- **n=36:** Gần như không phân biệt được với ảnh gốc
- **n=144:** Ảnh gốc (không nén)

**Lợi ích:** Giảm 144 chiều xuống 4 chiều = nén **36 lần** mà vẫn giữ được thông tin cơ bản!

***

## VI. Non-negative Matrix Factorization (NMF)

### 1. Ý tưởng

NMF phân tích ma trận dữ liệu không âm thành tích của hai ma trận không âm:

$$
\mathbf{X} \approx \mathbf{W} \mathbf{H}
$$

Trong đó:

- $ \mathbf{X} \in \mathbb{R}_+^{D \times N} $: dữ liệu gốc (không âm)
- $ \mathbf{W} \in \mathbb{R}_+^{D \times K} $: ma trận basis
- $ \mathbf{H} \in \mathbb{R}_+^{K \times N} $: ma trận coefficients
- $ K < \min(D, N) $


### 2. Hàm mục tiêu

Tối thiểu hóa Frobenius norm:

$$
\min_{\mathbf{W}, \mathbf{H}} \|\mathbf{X} - \mathbf{W}\mathbf{H}\|_F^2 \quad \text{subject to } \mathbf{W}, \mathbf{H} \geq 0
$$

### 3. So sánh PCA vs NMF

| Đặc điểm | PCA | NMF |
| :-- | :-- | :-- |
| **Ràng buộc** | Không | Không âm |
| **Thành phần** | Trực giao | Không trực giao |
| **Giá trị** | Có thể âm | Chỉ dương |
| **Ứng dụng** | Tổng quát | Ảnh, text, audio |
| **Giải thích** | Khó | Dễ (additive) |

### 4. Code Python

```python
from sklearn.decomposition import NMF

# Dữ liệu không âm (ví dụ: ảnh)
X_positive = np.abs(X)

# Áp dụng NMF
nmf = NMF(n_components=10, init='random', random_state=42)
W = nmf.fit_transform(X_positive)  # Shape: (n_samples, 10)
H = nmf.components_                 # Shape: (10, n_features)

# Reconstruction
X_reconstructed = W @ H

print(f"W shape: {W.shape}")
print(f"H shape: {H.shape}")
print(f"Reconstruction error: {nmf.reconstruction_err_:.4f}")
```


***

## VII. Tổng Kết 

### Khi nào dùng PCA?

**Nên dùng:**

- Giảm chiều dữ liệu nhiều chiều
- Tiền xử lý cho các thuật toán khác
- Trực quan hóa dữ liệu
- Loại bỏ multicollinearity
- Giảm overfitting

**Không nên dùng:**

- Dữ liệu categorical
- Cần giải thích features gốc
- Dữ liệu có cấu trúc phi tuyến (dùng t-SNE, UMAP)


### Checklist khi áp dụng PCA

- [ ] **Chuẩn hóa dữ liệu** (StandardScaler) trước khi PCA
- [ ] **Kiểm tra correlation** giữa các features
- [ ] **Chọn K phù hợp** (giữ 90-95% variance)
- [ ] **Vẽ Scree Plot** để xác định K
- [ ] **Kiểm tra reconstruction error**
- [ ] **Trực quan hóa** 2-3 thành phần chính đầu tiên
- [ ] **Lưu ý**: PCA là phương pháp tuyến tính


### Các biến thể của PCA

- **Kernel PCA**: Xử lý dữ liệu phi tuyến
- **Sparse PCA**: Tạo thành phần sparse (nhiều giá trị 0)
- **Incremental PCA**: Xử lý dữ liệu lớn không fit vào RAM
- **Probabilistic PCA**: Có mô hình xác suất


