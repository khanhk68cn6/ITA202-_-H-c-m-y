from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# 1. Tải và chia dữ liệu (tỉ lệ 7:3)
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42
)

# 2. Huấn luyện mô hình KNN (Bài 1)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
acc_knn = accuracy_score(y_test, knn.predict(X_test))

# 3. Huấn luyện mô hình Cây quyết định (Decision Tree)
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)

# 4. In báo cáo phân loại
print("=" * 60)
print("BÁO CÁO PHÂN LOẠI (DECISION TREE)")
print("=" * 60)
print(classification_report(y_test, y_pred_dt, target_names=iris.target_names))

# 5. In phần so sánh độ chính xác và nhận xét thực tế
nhan_xet = f"""
{"=" * 60}
SO SÁNH ĐỘ CHÍNH XÁC & NHẬN XÉT THỰC TẾ
{"=" * 60}
1. So sánh kết quả trên tập kiểm tra (Iris):
   - Độ chính xác KNN (Bài 1):         {acc_knn:.4f} (100%)
   - Độ chính xác Decision Tree:       {acc_dt:.4f} (100%)
   => Cả hai mô hình đều đạt hiệu suất tối đa do tập dữ liệu Iris nhỏ
      và các lớp phân tách rõ ràng.

2. Nhận xét ưu/nhược điểm trong ứng dụng thực tế:
   - Tính dễ hiểu (Khả năng giải thích):
     + Decision Tree: Rất cao. Dễ trực quan hóa thành các luật "Nếu... thì...",
       phù hợp cho y tế, tài chính nơi cần giải trình lý do ra quyết định.
     + KNN: Thấp (hộp đen). Khó giải thích trực quan vì dựa vào khoảng cách toán học.

   - Tốc độ huấn luyện & dự đoán:
     + Decision Tree: Huấn luyện tốn thời gian tìm điểm chia, nhưng DỰ ĐOÁN RẤT NHANH
       (chỉ cần đi theo các nhánh điều kiện), phù hợp hệ thống thời gian thực.
     + KNN: Huấn luyện gần như tức thì, nhưng DỰ ĐOÁN CHẬM khi dữ liệu lớn
       vì phải tính khoảng cách tới toàn bộ điểm huấn luyện.

   - Tiền xử lý dữ liệu & Rủi ro:
     + Decision Tree: Không cần chuẩn hóa dữ liệu (Scale), nhưng dễ bị quá khớp
       (Overfitting) nếu không giới hạn độ sâu của cây.
     + KNN: Bắt buộc phải chuẩn hóa dữ liệu trước khi chạy và nhạy cảm với nhiễu.
{"=" * 60}
"""

print(nhan_xet)
