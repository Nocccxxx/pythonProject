import numpy as np

def sigmoid(x):
    """Sigmoid激活函数"""
    return 1 / (1 + np.exp(-x))

def predict_price_with_given_weights(X_train, T_train, x_new, A, B, lambda_reg=0.01):
    """
    使用ELM模型及给定的隐层参数预测新样本的价格
    :param X_train: 训练集特征矩阵
    :param T_train: 训练集目标向量
    :param x_new: 新样本特征向量
    :param A: 隐层权重矩阵
    :param B: 隐层偏置向量
    :param lambda_reg: 正则化参数
    :return: 预测价格
    """
    # 计算隐层激活值矩阵 H
    H = sigmoid(np.dot(A, X_train.T) + B)
    print("计算隐层激活值矩阵 H:",H)
    
    # 求解输出层权重 beta
    beta = np.linalg.inv(np.dot(H, H.T) + lambda_reg * np.eye(A.shape[0])) @ np.dot(H, T_train)
    print("输出层权重 β:",beta)
    
    # 预测新样本的隐层激活值
    h_new = sigmoid(np.dot(A, x_new) + B)
    print("预测新样本的隐层激活值:",h_new)
    
    # 预测价格
    predicted_price = np.dot(beta.T, h_new)
    
    return predicted_price[0][0]

# 示例数据
X_train = np.array([[50, 2], [60, 3], [70, 2], [90, 3], [100, 4]])
T_train = np.array([[180], [220], [200], [260], [300]])

# 给定的隐层参数
A = np.array([[-0.5, 0.2], [0.3, -0.1]])
B = np.array([[-1], [0.5]])

# 新样本特征
x_new = np.array([[20], [2]])

# 预测新样本价格
predicted_price = predict_price_with_given_weights(X_train, T_train, x_new, A, B)
print(f"预测价格: {predicted_price:.2f}万元")

# 计算隐层激活值矩阵 H: [
# [7.62186519e-12 6.27260226e-14 3.46032144e-16 1.91880359e-20 1.57912682e-22],[9.99999773e-01 9.99999988e-01 9.99999999e-01 1.00000000e+00 1.00000000e+00]]
# 输出层权重 β: [[-3.93541785e-08],[ 2.31536940e+02]]
# 预测新样本的隐层激活值: [[1.92874985e-22],[1.00000000e+00]]
# 预测价格: 231.54万元
