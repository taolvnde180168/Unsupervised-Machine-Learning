

# Các loại khoảng cách trong phân cụm (Clustering)

Khoảng cách (distance) hoặc độ tương đồng (similarity) là yếu tố cốt lõi trong các thuật toán phân cụm không giám sát. Việc lựa chọn loại khoảng cách phù hợp sẽ ảnh hưởng trực tiếp đến kết quả phân nhóm dữ liệu.

## 1. Khoảng cách Euclid (Euclidean Distance)

- **Tên khác:** L2 distance, khoảng cách Pythagoras.
- **Ứng dụng:** Dữ liệu số liên tục, các bài toán mà cụm có dạng hình cầu.
- **Công thức giữa hai điểm ${x} = [x_1, ..., x_n] $ và $ {y} = [y_1, ..., y_n] $ trong không gian $ n $ chiều:**

$$
D_{Euclid}(\mathbf{x}, \mathbf{y}) = \sqrt{ \sum_{i=1}^n (x_i - y_i)^2 }
$$

## 2. Khoảng cách Manhattan (Manhattan Distance)

- **Tên khác:** L1 distance, khoảng cách "taxi".
- **Ứng dụng:** Dữ liệu nhiều chiều, khi các đặc trưng có ý nghĩa tương đương hoặc khi giá trị tuyệt đối quan trọng hơn bình phương.
- **Công thức:**

$$
D_{Manhattan}(\mathbf{x}, \mathbf{y}) = \sum_{i=1}^n |x_i - y_i|
$$

## 3. Khoảng cách Cosine (Cosine Distance/Similarity)

- **Ý nghĩa:** Đo góc giữa hai vector, nhấn mạnh hướng hơn là độ lớn.
- **Ứng dụng:** Dữ liệu văn bản, phân cụm tài liệu, khi tần suất xuất hiện quan trọng hơn tổng số lượng.
- **Công thức độ tương đồng cosine:**

$$
Sim_{cosine}(\mathbf{x}, \mathbf{y}) = \frac{ \mathbf{x} \cdot \mathbf{y} }{ \| \mathbf{x} \| \; \| \mathbf{y} \| }
$$

- **Công thức khoảng cách cosine:**

$$
D_{cosine}(\mathbf{x}, \mathbf{y}) = 1 - Sim_{cosine}(\mathbf{x}, \mathbf{y})
$$

## 4. Khoảng cách Jaccard (Jaccard Distance)

- **Ý nghĩa:** Đo độ khác biệt giữa hai tập hợp.
- **Ứng dụng:** Dữ liệu nhị phân, dữ liệu dạng tập hợp (ví dụ: so sánh các câu theo tập từ).
- **Công thức (với hai tập $ A $ và $ B $):**

$$
D_{Jaccard}(A, B) = 1 - \frac{ |A \cap B| }{ |A \cup B| }
$$

***

## Bảng tổng hợp

| Loại khoảng cách | Công thức LaTeX | Ứng dụng chính |
| :-- | :-- | :-- |
| Euclid | $ \sqrt{ \sum_{i=1}^n (x_i - y_i)^2 } $ | Dữ liệu số liên tục |
| Manhattan | $ \sum_{i=1}^n | x_i - y_i |
| Cosine | $ 1 - \frac{ \mathbf{x} \cdot \mathbf{y} }{ \| \mathbf{x} \| \| \mathbf{y} \| } \$ | Văn bản, tài liệu |
| Jaccard | $ 1 - \frac{ | A \cap B |}


***

## Lưu ý thực tiễn

- **Chọn loại khoảng cách phù hợp với bài toán và kiểu dữ liệu.**
- **Nên chuẩn hóa dữ liệu trước khi tính khoảng cách Euclid hoặc Manhattan.**
- **Khoảng cách Euclid nhạy cảm với outlier hơn Manhattan hoặc Cosine.**
- **Một số thuật toán phân cụm chỉ hỗ trợ một số loại khoảng cách nhất định (ví dụ: K-means thường dùng Euclid).**

***

## Ví dụ Python tính các loại khoảng cách

```python
import numpy as np
from scipy.spatial import distance

x = np.array([1, 2, 3])
y = np.array([2, 4, 6])

# Euclid
dist_euclid = np.linalg.norm(x - y)
# hoặc
distance.euclidean(x, y)

# Manhattan
dist_manhattan = np.sum(np.abs(x - y))
# hoặc
distance.cityblock(x, y)

# Cosine
dist_cosine = distance.cosine(x, y)
# Độ tương đồng: 1 - dist_cosine

# Jaccard (cho tập hợp)
A = set([1, 2, 3])
B = set([2, 3, 4])
dist_jaccard = 1 - len(A & B) / len(A | B)
```



