import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt  # sửa thêm import matplotlib cho phần vẽ

# 1. Mục tiêu phân tích:
# Phân cụm (clustering) để nhóm các giống hoa Iris tự nhiên
# Giúp nắm bắt cấu trúc dữ liệu, hỗ trợ phân tích sâu cho doanh nghiệp hạt giống hoa.

# 2. Mô tả dữ liệu
iris = load_iris()
X = iris.data
features = iris.feature_names
df = pd.DataFrame(X, columns=features)
print("Mô tả dữ liệu:")
print(df.describe())

# 3. Khám phá và làm sạch
# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Huấn luyện 3 mô hình phân cụm
# KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

# Phân cụm kế thừa (Agglomerative)
agglo = AgglomerativeClustering(n_clusters=3)
agglo_labels = agglo.fit_predict(X_scaled)

# DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_scaled)

# 5. Chọn mô hình khuyến nghị
# Ở đây chọn KMeans vì nó rõ ràng phân 3 nhóm, phù hợp với số giống hoa
recommended_model = 'KMeans'

# 6. Tóm tắt chính và insight
print(f"Mô hình đề xuất: {recommended_model}")
print("KMeans cluster centers:")
print(kmeans.cluster_centers_)

print("Phân bố cluster KMeans:")
print(pd.Series(kmeans_labels).value_counts())

# 7. Gợi ý bước tiếp theo
# Có thể thử PCA để giảm chiều dữ liệu trước khi phân cụm
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Vẽ biểu đồ phân bố 2 chiều theo KMeans
plt.scatter(X_pca[:,0], X_pca[:,1], c=kmeans_labels, cmap='viridis')
plt.title("Clustering visualization with PCA components")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.colorbar(label='Cluster')
plt.show()
