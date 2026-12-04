#Bài 2: Đánh giá mô hình với Cross-Validation
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

# 1. Tải tập dữ liệu 'digits' từ sklearn.datasets
digits = load_digits()
X, y = digits.data, digits.target

# 2. Khởi tạo mô hình Decision Tree
# Sử dụng random_state=42 để đảm bảo kết quả có thể tái lập (reproducible)
clf = DecisionTreeClassifier(random_state=42)

# 3. Đánh giá mô hình bằng 5-fold Cross-Validation
scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")

# 4. In ra mảng kết quả của 5 lần chạy và giá trị trung bình
print("Mảng Accuracy của 5 lần chạy (folds):", np.round(scores, 4))
for i, score in enumerate(scores, start=1):
  print(f"  - Fold {i}: {score:.4f} ({score*100:.2f}%)")

print(
    f"\nAccuracy trung bình: {scores.mean():.4f} (Độ lệch chuẩn: ±"
    f" {scores.std():.4f})"
)

#Tính khách quan cao hơn chia Train/Test 1 lần: Nếu vô tình chia trúng tập kiểm thử giống Fold 2, 
# bạn sẽ đánh giá mô hình chỉ đạt 71.94%; ngược lại nếu rơi vào Fold 4, kết quả lên tới 82.73%.
#Đánh giá độ ổn định: Giá trị trung bình 78.86% phản ánh năng lực tổng quát thực tế của Decision Tree trên toàn bộ tập dữ liệu, 
# còn độ lệch chuẩn ± 3.67% cho thấy cây quyết định đơn lẻ vẫn có độ biến động (variance) nhất định giữa các phần dữ liệu khác nhau.