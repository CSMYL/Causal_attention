import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datasets import IndexedReconstructDataset
import numpy as np


def load_creditcard_reconstruct_dataset(csv_path='../raw_data/creditcard.csv'):
    """
    加载 creditcard 数据集，并构造 IndexedReconstructDataset 和 v 向量。
    信用卡数据集共有31个特征：
    - 前30个特征（Time, V1-V28, Amount）都是连续特征
    - 最后一个特征（Class）是分类特征

    返回：
        dataset: IndexedReconstructDataset 实例
        v: np.ndarray，长度为 F 的向量，0 表示连续特征，1 表示分类特征
        num_classes_dict: dict，键为分类特征的索引，值为该特征的类别数
    """
    # 读取数据
    df = pd.read_csv(csv_path)
    
    # 根据位置定义连续和分类特征
    num_features = len(df.columns)
    cont_indices = list(range(num_features - 1))  # 除最后一列外都是连续特征
    cat_indices = [num_features - 1]  # 最后一列是分类特征

    # 标准化连续特征
    scaler = StandardScaler()
    df.iloc[:, cont_indices] = scaler.fit_transform(df.iloc[:, cont_indices])
    
    # 分类特征进行token化
    label_encoder = LabelEncoder()
    df.iloc[:, cat_indices[0]] = label_encoder.fit_transform(df.iloc[:, cat_indices[0]])

    # 构造 v 向量：0 表示连续特征，1 表示分类特征
    v = np.zeros(num_features, dtype=np.int64)
    v[cat_indices] = 1

    # 构造 num_classes_dict
    num_classes_dict = {
        cat_indices[0]: len(label_encoder.classes_)
    }

    dataset = IndexedReconstructDataset(df, cont_indices=cont_indices, cat_indices=cat_indices)

    return dataset, v, num_classes_dict 