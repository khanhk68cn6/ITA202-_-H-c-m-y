#Bài 4.4: Quy trình ML hoàn chỉnh - Phần 4: Áp dụng Logistic Regression vào tập Digits
# Bài 4.4: Quy trình ML hoàn chỉnh - Phần 4: Áp dụng Logistic Regression vào tập Digits
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# BƯỚC 1: LOAD DATA & PREPROCESS (STANDARD SCALER)
# ==============================================================================
digits = load_digits()
X = digits.data  # Mảng phẳng 64 pixel
y = digits.target  # Nhãn 10 lớp (từ 0 đến 9)

# Chia tập dữ liệu Train (80%) và Test (20%), dùng stratify=y giống Bài 4.2
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Chuẩn hóa dữ liệu (Scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================================================================
# BƯỚC 2: HUẤN LUYỆN MÔ HÌNH LOGISTIC REGRESSION (MULTI-CLASS)
# ==============================================================================
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# ==============================================================================
# BƯỚC 3: ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST
# ==============================================================================
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("--- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP DIGITS ---")
print(
    f"Độ chính xác (Accuracy) trên tập Test: {accuracy * 100:.2f}%"
    f" ({accuracy:.4f})\n"
)
print("Báo cáo phân loại chi tiết (10 chữ số 0-9):")
print(classification_report(y_test, y_pred))

# ==============================================================================
# BƯỚC 4: IN RA 5 MẪU DỰ ĐOÁN SAI CỦA MÔ HÌNH
# ==============================================================================
misclassified_indices = np.where(y_pred != y_test)[0]

print("--- DANH SÁCH 5 MẪU DỰ ĐOÁN SAI ĐẦU TIÊN ---")
print(
    f"Tổng số mẫu dự đoán sai trên tập Test: {len(misclassified_indices)} /"
    f" {len(y_test)} mẫu\n"
)

for i in range(min(5, len(misclassified_indices))):
  idx = misclassified_indices[i]
  print(
      f"Mẫu {i+1} (Index Test: {idx:3d}) -> "
      f"Nhãn thực tế: {y_test[idx]} | Nhãn dự đoán: {y_pred[idx]}"
  )

# Trực quan hóa 5 chữ số bị đoán sai (đồng bộ phong cách cmap='gray_r' từ Bài 4.1)
fig, axes = plt.subplots(1, 5, figsize=(12, 3))
for i in range(min(5, len(misclassified_indices))):
  idx = misclassified_indices[i]
  axes[i].imshow(X_test[idx].reshape(8, 8), cmap="gray_r")
  axes[i].set_title(
      f"Thuc te: {y_test[idx]}\nDu doan: {y_pred[idx]}", color="red"
  )
  axes[i].axis("off")

plt.suptitle("5 mẫu chữ số viết tay mô hình dự đoán sai", fontweight="bold")
plt.tight_layout()
plt.show()
