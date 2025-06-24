import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import os
import pandas as pd

# DAG图的邻接矩阵
adj_matrix = np.array([
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0]
])

v = np.array([0, 1, 0, 0, 0, 1, 0, 1])  # 0 表示连续型，1 表示分类型
G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)

# 可视化DAG图
def plot_dag(G, v):
    pos = nx.spring_layout(G, seed=42)
    # 根据特征类型设置节点颜色：连续型为蓝色，分类型为橙色
    node_colors = ['lightblue' if feature_type == 0 else 'orange' for feature_type in v]
    nx.draw(G, pos, with_labels=True, node_size=1000, node_color=node_colors, font_size=10, font_weight='bold',
            edge_color='gray')
    plt.show()


def generate_synthetic_data(adj_matrix, v, num_classes_dict, num_samples=2000, noise_level=0.05, cat_noise_prob=0.1, save_path=None):
    """生成合成数据
    
    Args:
        adj_matrix: 邻接矩阵，表示DAG结构
        v: 特征类型向量，0表示连续特征，1表示分类特征
        num_classes_dict: 分类特征的类别数字典，key为特征索引，value为类别数
        num_samples: 样本数量
        noise_level: 连续特征的噪声水平
        cat_noise_prob: 分类特征的噪声概率（随机变成其他类别的概率）
        save_path: 保存路径
        
    Returns:
        pd.DataFrame: 生成的数据
    """
    n_nodes = adj_matrix.shape[0]
    data = np.zeros((num_samples, n_nodes))

    for node in range(n_nodes):
        parents = np.where(adj_matrix[:, node] == 1)[0]
        if len(parents) == 0:
            if v[node] == 0:
                # 连续特征：使用正态分布
                data[:, node] = np.random.normal(loc=0.0, scale=1.0, size=num_samples)
            else:
                # 分类特征：确保类别平衡
                n_classes = num_classes_dict[node]
                data[:, node] = np.random.randint(0, n_classes, size=num_samples)
        else:
            parent_values = data[:, parents]
            weights = np.random.uniform(0.5, 1.0, size=len(parents)) * np.random.choice([-1, 1], size=len(parents))
            weighted_sum = np.dot(parent_values, weights)
            noise = noise_level * np.random.normal(loc=0.0, scale=1.0, size=num_samples)
            combined_value = weighted_sum + noise
            
            if v[node] == 0:
                # 连续特征：直接使用加权和加噪声
                data[:, node] = combined_value
            else:
                # 分类特征：根据父节点的影响直接确定类别
                n_classes = num_classes_dict[node]
                
                # 将combined_value映射到类别
                # 使用分位数来划分区间
                percentiles = np.linspace(0, 100, n_classes + 1)[1:-1]  # 去掉0和100
                thresholds = np.percentile(combined_value, percentiles)
                
                # 根据阈值确定类别
                data[:, node] = np.zeros(num_samples, dtype=int)
                for i, threshold in enumerate(thresholds):
                    data[combined_value > threshold, node] = i + 1
                
                # 添加分类噪声：有一定概率随机变成其他类别
                noise_mask = np.random.random(num_samples) < cat_noise_prob
                if np.any(noise_mask):
                    # 对于需要添加噪声的样本，随机选择一个新的类别
                    new_classes = np.random.randint(0, n_classes, size=np.sum(noise_mask))
                    data[noise_mask, node] = new_classes

    col_names = [f'Node_{i}_{"Cont" if v[i] == 0 else "Cat"}' for i in range(n_nodes)]
    df = pd.DataFrame(data, columns=col_names)

    # 分类特征保留整数
    for i, feature_type in enumerate(v):
        col = col_names[i]
        if feature_type == 1:
            df[col] = df[col].astype(int)
        else:
            # 连续特征保留5位小数
            df[col] = df[col].round(5)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"合成数据已保存至: {save_path}")

    return df


def load_and_parse_data(csv_path):
    """
    从合成CSV读取数据，自动识别连续和分类特征。

    返回：
        df: pandas.DataFrame
        cont_cols: 连续特征列名列表
        cat_cols: 分类特征列名列表
    """
    df = pd.read_csv(csv_path)
    
    # 按照原始顺序识别特征类型
    cont_cols = []
    cat_cols = []
    for col in df.columns:
        if col.endswith('_Cont'):
            cont_cols.append(col)
        elif col.endswith('_Cat'):
            cat_cols.append(col)

    print(f"识别到连续特征列: {cont_cols}")
    print(f"识别到分类特征列: {cat_cols}")
    return df, cont_cols, cat_cols

if __name__ == "__main__":
    df = generate_synthetic_data(adj_matrix, v, num_classes_dict={1: 2, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5}, num_samples=5000, noise_level=0.1, cat_noise_prob=0.1, save_path='../raw_data/synthetic_data.csv')
    print(df.head())
    plot_dag(G, v)