import pandas as pd
from sklearn.preprocessing import StandardScaler
from utils.generate_DAG_data import load_and_parse_data
from tabular_datasets import ReconstructDataset
import numpy as np


def load_synthetic_reconstruct_dataset(csv_path='../raw_data/synthetic_data.csv'):
    """
    加载 synthetic_data.csv，并构造 ReconstructDataset 和 v 向量。

    返回：
        dataset: ReconstructDataset 实例
        v: np.ndarray，长度为 F 的向量，0 表示连续特征，1 表示分类特征
    """
    # 读取和识别列
    df, cont_cols, cat_cols = load_and_parse_data(csv_path)

    # 标准化连续特征
    scaler = StandardScaler()
    df[cont_cols] = scaler.fit_transform(df[cont_cols])
    df[cat_cols] = df[cat_cols].astype(int)

    dataset = ReconstructDataset(df, cont_columns=cont_cols, cat_columns=cat_cols)

    # 构造 v 向量（0 表示连续，1 表示分类）
    v = []
    for col in cont_cols + cat_cols:
        v.append(0 if col in cont_cols else 1)
    v = np.array(v, dtype=np.int64)

    return dataset, v