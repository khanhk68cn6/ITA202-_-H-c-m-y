# Bài 1: Phân loại với K-Nearest Neighbors (KNN)
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# 1. Tải tập dữ liệu iris
iris = load_iris()
X = iris.data  # Các đặc trưng (features)
y = iris.target  # Nhãn lớp (labels)

# 2. Chia dữ liệu theo tỉ lệ 7:3 (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. Khởi tạo và huấn luyện mô hình KNN với n_neighbors=5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# 4. Dự đoán trên tập kiểm tra và tính độ chính xác
y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Độ chính xác (Accuracy): {accuracy:.4f}")
