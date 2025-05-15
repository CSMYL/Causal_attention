import torch
from torch.utils.data import Dataset
import pandas as pd


class ReconstructDataset(Dataset):
    def __init__(self, df, cont_columns, cat_columns):
        """
        用于重建任务的数据集。

        :param df: pandas.DataFrame，完整数据。
        :param cont_columns: 连续特征列名（会被标准化）
        :param cat_columns: 离散特征列名（保留整数编码）
        """
        self.df = df
        self.cont_columns = cont_columns
        self.cat_columns = cat_columns

        # 单独处理每类特征
        self.cont_values = df[cont_columns].astype('float32').values
        self.cat_values = df[cat_columns].astype('int64').values  # 分类特征为 long

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        返回：
            x: tuple (cont_tensor, cat_tensor)
            y: tuple (cont_tensor, cat_tensor) — 原样返回，用于重建任务
        """
        cont = torch.tensor(self.cont_values[idx], dtype=torch.float32)
        cat = torch.tensor(self.cat_values[idx], dtype=torch.long)

        x = (cont, cat)
        y = (cont.clone(), cat.clone())  # 克隆防止 inplace 改动

        return x, y