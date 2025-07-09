import pandas as pd
from sklearn.preprocessing import LabelEncoder
from datasets import IndexedReconstructDataset
import numpy as np


def load_cardio_reconstruct_dataset(csv_path='../raw_data/cardio.csv'):
    """
    加载 cardio 数据集，并构造 IndexedReconstructDataset 和 v 向量。
    cardio数据集共有12个特征：
    - 所有12个特征都是分类特征

    返回：
        dataset: IndexedReconstructDataset 实例
        v: np.ndarray，长度为 F 的向量，0 表示连续特征，1 表示分类特征
        num_classes_dict: dict，键为分类特征的索引，值为该特征的类别数
    """
    # 读取数据（没有列名）
    df = pd.read_csv(csv_path, header=None)
    
    # 所有列都是分类特征
    num_features = len(df.columns)
    cont_indices = []  # 没有连续特征
    cat_indices = list(range(num_features))  # 所有列都是分类特征

    # 对所有分类特征进行token化
    label_encoders = {}
    for col_idx in cat_indices:
        label_encoder = LabelEncoder()
        df.iloc[:, col_idx] = label_encoder.fit_transform(df.iloc[:, col_idx])
        label_encoders[col_idx] = label_encoder

    # 构造 v 向量：所有特征都是分类特征
    v = np.ones(num_features, dtype=np.int64)  # 全为1，表示所有特征都是分类特征

    # 构造 num_classes_dict
    num_classes_dict = {}
    for col_idx in cat_indices:
        num_classes_dict[col_idx] = len(label_encoders[col_idx].classes_)

    dataset = IndexedReconstructDataset(df, cont_indices=cont_indices, cat_indices=cat_indices)

    return dataset, v, num_classes_dict 