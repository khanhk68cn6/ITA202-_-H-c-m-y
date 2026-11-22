#Bài 1:: Xây dựng mô hình Logistic Regression
# 1. Import các thư viện cần thiết
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 2. Load dữ liệu breast_cancer
data = load_breast_cancer()
X = data.data  # Các đặc trưng (features)
y = data.target  # Nhãn phân loại (0: Ác tính - malignant, 1: Lành tính - benign)

# 3. Chia dữ liệu thành tập Train (80%) và Test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Chuẩn hóa dữ liệu (Feature Scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Khởi tạo và huấn luyện mô hình Logistic Regression
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# 6. Dự đoán và đánh giá trên tập Test
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

# 7. In phần định nghĩa và giải thích ý nghĩa các chỉ số ra màn hình
print("=" * 65)
print("GIẢI THÍCH Ý NGHĨA CÁC CHỈ SỐ TRONG BÁO CÁO TRÊN:")
print(
    "- malignant (Lớp 0): Khối u Ác tính | benign (Lớp 1): Khối u Lành tính"
)
print(
    "- Precision (Độ chuẩn xác): Trong các ca máy đoán là Ác tính, bao nhiêu % là"
    " đoán đúng."
)
print(
    "  -> Precision cao giúp giảm 'báo động giả' (người khỏe bị đoán nhầm có"
    " bệnh)."
)
print(
    "- Recall (Độ nhạy): Trong tổng số ca thực tế bị Ác tính, máy tìm ra được"
    " bao nhiêu %."
)
print(
    "  -> Recall cao rất quan trọng trong y tế để tránh bỏ sót bệnh nhân ung"
    " thư."
)
print(
    "- F1-score: Trung bình điều hòa giữa Precision và Recall (càng gần 1.0 càng"
    " tốt)."
)
print(
    "- Support: Số lượng mẫu thực tế của từng nhóm trong tập Test (43 Ác tính,"
    " 71 Lành tính)."
)
print("=" * 65)
# Tránh rò rỉ dữ liệu (Data Leakage): Bạn phải chia tập Train/Test trước rồi mới dùng StandardScaler. Hàm fit_transform() chỉ áp dụng trên X_train, còn X_test chỉ dùng transform().
# Tham số random_state: Đặt một giá trị cố định (ví dụ 42) giúp kết quả chia dữ liệu giống nhau ở mỗi lần chạy, dễ dàng kiểm tra và đối chiếu.

#Bài 2: Đánh giá mô hình phân loại
# Import thêm các hàm đánh giá từ sklearn.metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
)

# 1. Sử dụng mô hình (model) từ Bài 1 để dự đoán trên tập Test đã chuẩn hóa
y_pred = model.predict(X_test_scaled)

# 2. Tính toán các chỉ số riêng lẻ
# Lưu ý: Trong bộ dữ liệu này, nhãn 0 là Ác tính (malignant), nhãn 1 là Lành tính (benign).
# Mặc định hàm tính cho nhãn 1 (pos_label=1). Nếu muốn tính cho ca Ác tính (nhãn 0), ta thêm pos_label=0.
acc = accuracy_score(y_test, y_pred)
prec = precision_score(
    y_test, y_pred, pos_label=0
)  # Tính cho nhóm Ác tính (malignant)
rec = recall_score(
    y_test, y_pred, pos_label=0
)  # Tính cho nhóm Ác tính (malignant)

# 3. In kết quả các chỉ số
print("=== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST_ BÀI 2===")
print(f"1. Accuracy Score (Độ chính xác tổng thể) : {acc:.4f}")
print(f"2. Precision Score (Nhóm Ác tính - lớp 0) : {prec:.4f}")
print(f"3. Recall Score (Nhóm Ác tính - lớp 0)    : {rec:.4f}")

# 4. In báo cáo phân loại chi tiết
print("\n=== BÁO CÁO PHÂN LOẠI CHI TIẾT (CLASSIFICATION REPORT) ===")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# Tham số pos_label=0: Trong sklearn, các hàm precision_score() và recall_score() mặc định tính cho nhãn 1 (benign - Lành tính). Tuy nhiên, trong y tế, đối tượng cần quan tâm phát hiện là ca bệnh Ác tính (malignant - nhãn 0), nên truyền pos_label=0 sẽ phản ánh sát thực tế hơn. (Nếu giảng viên yêu cầu để mặc định, bạn chỉ cần bỏ đoạn , pos_label=0 đi).
# Chạy nối tiếp: Đoạn code trên dùng lại các biến model, X_test_scaled, y_test, và data đã khởi tạo ở Bài 1, vì vậy bạn cần chạy code Bài 1 trước rồi mới chạy Bài 2 trong cùng một file hoặc notebook.

# Bài 3: Ma trận nhầm lẫn (Confusion Matrix)

# Import thêm thư viện vẽ biểu đồ và tạo ma trận nhầm lẫn
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# 1. Tạo ma trận nhầm lẫn từ kết quả thực tế (y_test) và dự đoán (y_pred) ở Bài 2
cm = confusion_matrix(y_test, y_pred)
print("=== MA TRẬN NHẦM LẪN (CONFUSION MATRIX)_ Bài 3===")
print(cm)

# 2. Trực quan hóa ma trận bằng ConfusionMatrixDisplay
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=data.target_names
)
disp.plot(cmap=plt.cm.Blues)  # Sử dụng tông màu xanh dương cho dễ nhìn
plt.title("Ma trận nhầm lẫn - Dự đoán Ung thư vú")
plt.xlabel("Nhãn mô hình dự đoán (Predicted)")
plt.ylabel("Nhãn thực tế (Actual)")
plt.show()

# ==============================================================================
# 3. GIẢI THÍCH CÁC THÀNH PHẦN: TP, TN, FP, FN QUA COMMENT
# Trong bộ dữ liệu breast_cancer:
# - Lớp 0 (malignant): Ác tính (Có bệnh)
# - Lớp 1 (benign)   : Lành tính (Không bệnh - Lớp Positive mặc định của sklearn)
#
# Nếu xét theo chuẩn quy ước của sklearn (Lớp 1 là Positive, Lớp 0 là Negative):
# - TN (True Negative  = 41): Thực tế Ác tính (0) và mô hình đoán đúng Ác tính (0).
# - FP (False Positive = 2) : Thực tế Ác tính (0) nhưng mô hình đoán nhầm Lành tính (1) -> NGUY HIỂM (Bỏ sót bệnh).
# - FN (False Negative = 1) : Thực tế Lành tính (1) nhưng mô hình đoán nhầm Ác tính (0) -> Báo động giả.
# - TP (True Positive  = 70): Thực tế Lành tính (1) và mô hình đoán đúng Lành tính (1).
#
# Lưu ý y tế: Nếu quy ước "Có bệnh - Ác tính (0)" là Positive thì vị trí TN và TP
# sẽ đảo ngược cho nhau (khi đó có 41 ca TP phát hiện đúng bệnh và 2 ca FN bỏ sót bệnh).
# ==============================================================================
