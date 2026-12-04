#Bài 3: Tinh chỉnh siêu tham số (Tuning) với Grid Search
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

# 1. Tải tập dữ liệu 'breast_cancer' từ sklearn.datasets
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Khởi tạo mô hình K-Nearest Neighbors (KNN)
knn = KNeighborsClassifier()

# 3. Cấu hình dictionary chứa các siêu tham số cần tinh chỉnh
param_grid = {
    "n_neighbors": list(range(1, 21)),  # Từ 1 đến 20
    "weights": ["uniform", "distance"],
}

# 4. Sử dụng GridSearchCV với k=5 để tìm bộ tham số tốt nhất
grid_search = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,  # Tận dụng tối đa nhân CPU để chạy nhanh hơn
)
grid_search.fit(X, y)

# 5. In ra bộ tham số tốt nhất và độ chính xác cao nhất
print("Bộ tham số tốt nhất (best_params_):", grid_search.best_params_)
print(
    f"Độ chính xác cao nhất (best_score_): {grid_search.best_score_:.4f}"
    f" ({grid_search.best_score_*100:.2f}%)"
)

#n_neighbors = 13: Mô hình đạt khả năng tổng quát hóa tốt nhất khi xét 13 điểm láng giềng gần nhất để bỏ phiếu phân loại. 
# Nếu chọn số láng giềng quá nhỏ (như 1 hoặc 2), mô hình dễ bị nhiễu (Overfitting); 
# nếu quá lớn (gần 20), ranh giới phân loại bị làm mượt quá mức (Underfitting).

# weights = 'uniform': Tất cả 13 láng giềng đều có trọng số ngang nhau khi bỏ phiếu (thay vì ưu tiên điểm ở gần hơn như 'distance'), 
# giúp giảm ảnh hưởng của các điểm dữ liệu dị biệt cục bộ.
#Lưu ý thực tế với KNN: Vì KNN tính khoảng cách trực tiếp giữa các đặc trưng nên rất nhạy cảm với độ lớn đơn vị đo. 
# Nếu kết hợp thêm bước chuẩn hóa dữ liệu (StandardScaler) trong một Pipeline trước khi chạy GridSearchCV, 
# độ chính xác có thể tăng từ 93.32% lên khoảng 96% – 97%.