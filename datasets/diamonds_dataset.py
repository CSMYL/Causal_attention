import pandas as pd
from datasets import IndexedReconstructDataset
import numpy as np


def load_diamonds_reconstruct_dataset(csv_path='../raw_data/diamonds.csv'):
    """
    加载 diamonds 数据集，并构造 IndexedReconstructDataset 和 v 向量。
    diamonds数据集共有10个特征：
    - 所有10个特征都是连续特征（已经标准化）

    返回：
        dataset: IndexedReconstructDataset 实例
        v: np.ndarray，长度为 F 的向量，0 表示连续特征，1 表示分类特征
        num_classes_dict: dict，键为分类特征的索引，值为该特征的类别数
    """
    # 读取数据（没有列名）
    df = pd.read_csv(csv_path, header=None)
    
    # 所有列都是连续特征
    num_features = len(df.columns)
    cont_indices = list(range(num_features))  # 所有列都是连续特征
    cat_indices = []  # 没有分类特征

    # 连续特征已经标准化，不需要额外处理
    # 构造 v 向量：所有特征都是连续特征
    v = np.zeros(num_features, dtype=np.int64)  # 全为0，表示所有特征都是连续特征

    # 构造 num_classes_dict（空字典，因为没有分类特征）
    num_classes_dict = {}

    dataset = IndexedReconstructDataset(df, cont_indices=cont_indices, cat_indices=cat_indices)

    return dataset, v, num_classes_dict 