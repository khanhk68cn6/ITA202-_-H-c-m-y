#Bài 2: Gom cụm với K-Means( Bài 5.1)
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# 1. Tạo tập dữ liệu giả lập gồm 300 điểm chia thành 3 cụm
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)

# 2. Khởi tạo và huấn luyện mô hình K-Means với 3 cụm
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)

# Lấy tọa độ của 3 tâm cụm (centroids)
centroids = kmeans.cluster_centers_

# 3. Trực quan hóa kết quả bằng biểu đồ tán xạ (scatter plot)
plt.figure(figsize=(8, 6))

# Vẽ các điểm dữ liệu được tô màu theo cụm dự đoán
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_kmeans,
    cmap="viridis",
    s=50,
    alpha=0.7,
    label="Điểm dữ liệu",
)

# Vẽ các tâm cụm (centroids) nổi bật bằng dấu X màu đỏ
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    c="red",
    s=200,
    marker="X",
    edgecolors="black",
    label="Tâm cụm (Centroids)",
)

plt.title("Kết quả gom cụm K-Means với 3 cụm")
plt.xlabel("Đặc trưng 1 (Feature 1)")
plt.ylabel("Đặc trưng 2 (Feature 2)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()
