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
        
        # 保持原始列顺序
        self.all_columns = list(df.columns)  # 使用DataFrame的原始列顺序
        self.column_types = {col: 'cont' if col in cont_columns else 'cat' for col in self.all_columns}
        
        # 将所有特征转换为张量
        self.values = {}
        for col in self.all_columns:
            if col in cont_columns:
                self.values[col] = torch.tensor(df[col].values, dtype=torch.float32)
            else:
                self.values[col] = torch.tensor(df[col].values, dtype=torch.long)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        返回：
            x: 按原始顺序排列的特征张量
            y: 按原始顺序排列的目标张量
        """
        # 按原始顺序获取特征
        x = torch.stack([self.values[col][idx] for col in self.all_columns])
        y = x.clone()  # 克隆防止 inplace 改动
        
        return x, y


class IndexedReconstructDataset(Dataset):
    def __init__(self, df, cont_indices, cat_indices):
        """
        用于重建任务的数据集（基于索引版本）。

        :param df: pandas.DataFrame，完整数据。
        :param cont_indices: 连续特征索引列表
        :param cat_indices: 分类特征索引列表
        """
        self.df = df
        self.cont_indices = cont_indices
        self.cat_indices = cat_indices
        
        # 保持原始列顺序
        self.all_columns = list(df.columns)  # 使用DataFrame的原始列顺序
        self.column_types = {}
        
        # 根据索引确定每列的类型
        for i, col in enumerate(self.all_columns):
            if i in cont_indices:
                self.column_types[col] = 'cont'
            elif i in cat_indices:
                self.column_types[col] = 'cat'
            else:
                # 默认情况下，如果索引不在任何列表中，认为是连续特征
                self.column_types[col] = 'cont'
        
        # 将所有特征转换为张量
        self.values = {}
        for i, col in enumerate(self.all_columns):
            if i in cont_indices:
                self.values[col] = torch.tensor(df[col].values, dtype=torch.float32)
            else:
                self.values[col] = torch.tensor(df[col].values, dtype=torch.long)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        返回：
            x: 按原始顺序排列的特征张量
            y: 按原始顺序排列的目标张量
        """
        # 按原始顺序获取特征
        x = torch.stack([self.values[col][idx] for col in self.all_columns])
        y = x.clone()  # 克隆防止 inplace 改动
        
        return x, y