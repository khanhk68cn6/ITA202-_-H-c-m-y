# Bài 4: Xây dựng quy trình hoàn chỉnh - Lựa chọn mô hình
from sklearn.datasets import load_wine  # Dùng thử tập dữ liệu Wine để thấy rõ sự khác biệt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def evaluate_models(X_train, X_test, y_train, y_test):
    """Huấn luyện và đánh giá 3 mô hình: Logistic Regression, KNN và Decision Tree.
       Trả về một dictionary chứa độ chính xác của từng mô hình.
    """
    # 1. Khởi tạo danh sách các mô hình cần đánh giá
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=5000, random_state=42
        ),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    results = {}

    # 2. Lặp qua từng mô hình để huấn luyện và tính độ chính xác
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
    return results


# --- CHẠY THỬ NGHIỆM HÀM ---
# Tải dữ liệu mẫu (Wine dataset gồm 178 mẫu, 13 đặc trưng, 3 lớp)
data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42
)

# Gọi hàm đánh giá
scores = evaluate_models(X_train, X_test, y_train, y_test)

# In bảng so sánh kết quả và gợi ý mô hình tốt nhất
print("=" * 45)
print("KẾT QUẢ ĐÁNH GIÁ CÁC MÔ HÌNH")
print("=" * 45)
for model_name, accuracy in scores.items():
    print(f"- {model_name:<28}: {accuracy:.4f} ({accuracy*100:.2f}%)")

best_model = max(scores, key=scores.get)
print("-" * 45)
print(
    f"=> Mô hình tốt nhất: {best_model} (Độ chính xác: {scores[best_model]:.4f})"
)
print("=" * 45)
