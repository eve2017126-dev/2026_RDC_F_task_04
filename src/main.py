import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# =====================
# 1. 读取数据
# =====================

import os
# 获取脚本所在目录的父目录
base_dir = os.path.dirname(os.path.dirname(__file__))
data_path = os.path.join(base_dir, "data", "Iris.csv")
df = pd.read_csv(data_path)

# =====================
# 2. 数据预处理
# =====================

# 提取特征矩阵：取第2-5列（跳过ID列）
X = df.iloc[:, 1:5].values
# 提取标签：取第6列（花的种类）
y = df.iloc[:, 5].values

# 标签编码：将字符串标签转换为整数
# LabelEncoder会将每个唯一的字符串标签映射为一个整数（0, 1, 2）
le = LabelEncoder()
y = le.fit_transform(y)

# =====================
# 3. 数据标准化
# =====================

# StandardScaler会将数据标准化为均值为0，标准差为1
scaler = StandardScaler()
X = scaler.fit_transform(X)

# =====================
# 4. 划分数据集
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42
)

# =====================
# 5. Softmax函数
# =====================
def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)  # 防止溢出
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# =====================
# 6. 初始化参数
# =====================
n_features = X_train.shape[1]
n_classes = num_classes

# 初始化权重和偏置，权重使用小随机数，偏置初始化为0
W = np.random.randn(n_features, n_classes) * 0.01
b = np.zeros((1, n_classes))

# 学习率和训练轮数
lr = 0.1
epochs = 1000

# =====================
# 7. 训练过程（梯度下降）
# =====================
for i in range(epochs):

    # 前向传播
    z = np.dot(X_train, W) + b
    y_pred = softmax(z)

    # 计算交叉熵损失
    loss = -np.mean(np.sum(y_train * np.log(y_pred + 1e-8), axis=1))

    # 反向传播
    dz = y_pred - y_train
    dW = np.dot(X_train.T, dz) / X_train.shape[0]
    db = np.sum(dz, axis=0, keepdims=True) / X_train.shape[0]

    # 参数更新（梯度下降）
    W -= lr * dW
    b -= lr * db

     # 每100轮打印一次损失值，观察训练进度
    if i % 100 == 0:
        print(f"Epoch {i}, Loss: {loss:.4f}")

# =====================
# 8. 预测
# =====================

def predict(X):
    z = np.dot(X, W) + b
    return np.argmax(softmax(z), axis=1)

y_test_label = np.argmax(y_test, axis=1)
y_pred = predict(X_test)

# =====================
# 9. 模型评估）（准确率）
# =====================
acc = np.mean(y_pred == y_test_label)
print("Test Accuracy:", acc)