#Bài 4: Chương trình hoàn chỉnh - Xây dựng và Tối ưu mô hình
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Tải dữ liệu 'wine' từ sklearn.datasets
wine = load_wine()
X, y = wine.data, wine.target

# 2. Chia dữ liệu thành Train (80%) và Test set (20%)
# stratify=y giúp giữ nguyên tỷ lệ các lớp rượu giữa tập Train và Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3 & 4. Tạo Pipeline kết hợp StandardScaler và mô hình SVC
pipeline = Pipeline([("scaler", StandardScaler()), ("svc", SVC(random_state=42))])

# 5. Thiết lập lưới tham số và dùng GridSearchCV trên tập Train
# Lưu ý: Tên tham số trong Pipeline có dạng 'tên_bước__tên_tham_số'
param_grid = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__kernel": ["linear", "rbf", "poly"],
    "svc__gamma": ["scale", "auto", 0.01, 0.1],
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=1,  # Đặt n_jobs=1 để chạy ổn định trên Windows
)

# 6. Huấn luyện và tự động refit mô hình tốt nhất trên toàn bộ tập Train
grid_search.fit(X_train, y_train)

print("Bộ tham số tốt nhất (best_params_):", grid_search.best_params_)
print(
    "Độ chính xác trung bình trên tập Train (CV score):"
    f" {grid_search.best_score_:.4f}"
)

# 7. Dự đoán trên tập Test và in ra classification_report
y_pred = grid_search.predict(X_test)

print(
    f"\nĐộ chính xác trên tập Test (Accuracy): {accuracy_score(y_test, y_pred):.4f}"
)
print("\nBáo cáo phân loại chi tiết (Classification Report):")
print(classification_report(y_test, y_pred, target_names=wine.target_names))

#Tại sao phải dùng Pipeline thay vì gọi scaler.fit_transform(X) trước khi chia Train/Test? 
# Nếu chuẩn hóa trước khi chia hoặc trước khi chạy Cross-Validation,
# thông tin trung bình và độ lệch chuẩn của tập kiểm thử sẽ lọt vào quá trình huấn luyện (gây sai lệch đánh giá). 
# Pipeline đảm bảo StandardScaler chỉ học tham số từ phần dữ liệu Train trong từng fold.