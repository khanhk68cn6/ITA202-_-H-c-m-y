#Bài 1: Nhận biết Overfitting và Underfitting
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# 1. Tạo tập dữ liệu giả (hàm sin có nhiễu)
np.random.seed(42)
X = np.sort(np.random.rand(30))  # 30 điểm ngẫu nhiên trong [0, 1]
y = np.sin(2 * np.pi * X) + np.random.normal(
    0, 0.2, size=X.shape
)  # Thêm nhiễu Gaussian

# Dữ liệu mịn để vẽ đường cong dự đoán và đường hàm sin gốc
X_test = np.linspace(0, 1, 200)
y_true = np.sin(2 * np.pi * X_test)

# 2. Huấn luyện 3 mô hình với bậc 1, 4, 15 và vẽ biểu đồ
degrees = [1, 4, 15]
titles = [
    "Bậc 1: Underfitting\n(Bias cao - Variance thấp)",
    "Bậc 4: Good fit\n(Cân bằng Bias - Variance)",
    "Bậc 15: Overfitting\n(Bias thấp - Variance cao)",
]

plt.figure(figsize=(15, 5))

for i, deg in enumerate(degrees):
  ax = plt.subplot(1, 3, i + 1)

  # Tạo pipeline kết hợp PolynomialFeatures và LinearRegression
  model = make_pipeline(PolynomialFeatures(deg), LinearRegression())
  model.fit(X[:, np.newaxis], y)
  y_pred = model.predict(X_test[:, np.newaxis])

  # Vẽ đường dự đoán, hàm gốc và dữ liệu huấn luyện
  plt.plot(
      X_test, y_pred, color="red", linewidth=2, label=f"Dự đoán (Bậc {deg})"
  )
  plt.plot(
      X_test,
      y_true,
      color="green",
      linestyle="--",
      label="Hàm gốc sin(2πx)",
  )
  plt.scatter(X, y, color="blue", s=30, alpha=0.7, label="Dữ liệu có nhiễu")

  plt.title(titles[i], fontsize=12, fontweight="bold")
  plt.xlabel("X")
  plt.ylabel("y")
  plt.ylim(-1.6, 1.6)
  plt.legend(loc="upper right")
  plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


#Bậc 1	Là một đường thẳng đơn giản cắt ngang qua đám mây dữ liệu, không uốn theo hình sóng sin.	
# Underfitting (Chưa khớp)
# Bias cao (Độ chệch cao): Mô hình quá đơn giản nên đưa ra giả định sai lệch về bản chất phi tuyến của dữ liệu, dẫn đến sai số lớn trên cả tập huấn luyện lẫn dữ liệu thực tế.
#Variance thấp: Đường thẳng ít bị thay đổi nếu ta thay đổi một vài điểm dữ liệu.


#Bậc 4	Là một đường cong trơn mượt, bám sát hình dạng của hàm gốc \(\sin(2\pi x)\) và bỏ qua các điểm nhiễu cục bộ.	
#Good fit (Khớp tốt)	
# Cân bằng Bias - 
# Variance: Mô hình đủ linh hoạt để nắm bắt quy luật thực sự của dữ liệu mà không bị đánh lừa bởi nhiễu ngẫu nhiên, cho khả năng tổng quát hóa tốt nhất.


#Bậc 15	Là một đường gấp khúc, dao động dữ dội (đặc biệt ở hai đầu mút) để cố gắng đi qua gần như mọi điểm dữ liệu xanh.	
# Overfitting (Quá khớp)	
# Bias rất thấp: Sai số trên tập huấn luyện gần như bằng 0 vì mô hình "học thuộc lòng" cả dữ liệu lẫn nhiễu.
#Variance cao (Phương sai cao): Mô hình quá nhạy cảm với từng biến động nhỏ (nhiễu); chỉ cần thay đổi nhẹ tập dữ liệu đầu vào, 
#hình dạng đường cong bậc 15 sẽ biến đổi hoàn toàn và dự đoán sai lệch nghiêm trọng trên dữ liệu mới.
