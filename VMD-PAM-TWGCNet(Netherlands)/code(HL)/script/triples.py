import pickle
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 加载数据
with open('D:\jmh\TGCRN-yuan\data\Wind_data_NL\dataset.pkl', 'rb') as f:
    data = pickle.load(f)

# 使用训练数据
train_data = data['train']  # shape: [T, N, C]
wind_speed = train_data[:, :, 2]  # 取风速特征 [T, N]

# 转置为 [N, T 方便计算节点之间的相关性]
wind_speed_T = wind_speed.T  # shape: [N, T]

# 计算相关系数矩阵
corr_matrix = np.corrcoef(wind_speed_T)

# 生成三元组 (head, rel, tail)，当相关性 > 0.7 时
threshold = 0.7
triples = []
num_nodes = corr_matrix.shape[0]

for i in range(num_nodes):
    for j in range(num_nodes):
        if i != j and corr_matrix[i, j] > threshold:
            triples.append((i, 0, j))  # rel_type 为 0，代表皮尔逊关系

# 保存三元组为 .pkl file
with open('D:\jmh\TGCRN-yuan\data\wind\pearson_triples.pkl', 'wb') as f:
    pickle.dump(triples, f)

# 可视化相关矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Wind Speed Correlation Between Stations")
plt.xlabel("Station")
plt.ylabel("Station")
plt.tight_layout()
plt.show()
