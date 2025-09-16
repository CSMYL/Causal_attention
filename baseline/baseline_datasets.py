import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import sys
import os

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from datasets.creditcard_dataset import load_creditcard_reconstruct_dataset
from datasets.synthetic_dataset import load_synthetic_reconstruct_dataset
from datasets.adult_dataset import load_adult_reconstruct_dataset
from datasets.cardio_dataset import load_cardio_reconstruct_dataset
from datasets.diamonds_dataset import load_diamonds_reconstruct_dataset
from datasets.diamonds_mixed_dataset import load_diamonds_mixed_reconstruct_dataset
from datasets.housing_dataset import load_housing_reconstruct_dataset
from datasets.elevator_dataset import load_elevator_reconstruct_dataset
from datasets.housesale_dataset import load_housesale_reconstruct_dataset

class BaselineDataset(Dataset):
    """Baseline专用的数据集，输入x输出y的标准格式"""
    def __init__(self, x, y):
        self.x = x
        self.y = y
        
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def load_creditcard_baseline_dataset():
    """加载CreditCard数据集，转换为baseline格式"""
    # 加载原始数据集
    dataset_obj, v, num_classes_dict = load_creditcard_reconstruct_dataset()
    
    # 获取一个样本查看结构
    sample_x, sample_y = dataset_obj[0]
    
    # 分离输入特征和目标特征
    # 假设最后一列是目标特征
    target_idx = len(v) - 1
    
    # 提取输入特征（除了目标特征的所有特征）
    x_data = []
    y_data = []
    
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        # 输入特征：除了目标特征的所有特征
        x = sample_x.clone()
        x[target_idx] = 0  # 将目标特征位置设为0（或者可以完全移除）
        # 目标：目标特征的值
        y = sample_y[target_idx].unsqueeze(0)  # 确保是2D tensor
        
        x_data.append(x)
        y_data.append(y)
    
    # 转换为tensor
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    
    # 创建baseline数据集
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    
    return baseline_dataset, v, num_classes_dict, target_idx

def load_synthetic_baseline_dataset():
    """加载Synthetic数据集，转换为baseline格式"""
    # 加载原始数据集
    dataset_obj, v, num_classes_dict = load_synthetic_reconstruct_dataset()
    
    # 获取一个样本查看结构
    sample_x, sample_y = dataset_obj[0]
    
    # 分离输入特征和目标特征
    target_idx = len(v) - 1
    
    # 提取输入特征和目标特征
    x_data = []
    y_data = []
    
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        # 输入特征：除了目标特征的所有特征
        x = sample_x.clone()
        x[target_idx] = 0  # 将目标特征位置设为0
        # 目标：目标特征的值
        y = sample_y[target_idx].unsqueeze(0)
        
        x_data.append(x)
        y_data.append(y)
    
    # 转换为tensor
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    
    # 创建baseline数据集
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    
    return baseline_dataset, v, num_classes_dict, target_idx

def load_adult_baseline_dataset():
    """加载Adult数据集，转换为baseline格式"""
    # 加载原始数据集
    dataset_obj, v, num_classes_dict = load_adult_reconstruct_dataset()
    
    # 分离输入特征和目标特征
    target_idx = len(v) - 1
    
    # 提取输入特征和目标特征
    x_data = []
    y_data = []
    
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        # 输入特征：除了目标特征的所有特征
        x = sample_x.clone()
        x[target_idx] = 0  # 将目标特征位置设为0
        # 目标：目标特征的值
        y = sample_y[target_idx].unsqueeze(0)
        
        x_data.append(x)
        y_data.append(y)
    
    # 转换为tensor
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    
    # 创建baseline数据集
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    
    return baseline_dataset, v, num_classes_dict, target_idx

def load_cardio_baseline_dataset():
    """加载Cardio数据集，转换为baseline格式"""
    # 加载原始数据集
    dataset_obj, v, num_classes_dict = load_cardio_reconstruct_dataset()
    
    # 分离输入特征和目标特征
    target_idx = len(v) - 1
    
    # 提取输入特征和目标特征
    x_data = []
    y_data = []
    
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        # 输入特征：除了目标特征的所有特征
        x = sample_x.clone()
        x[target_idx] = 0  # 将目标特征位置设为0
        # 目标：目标特征的值
        y = sample_y[target_idx].unsqueeze(0)
        
        x_data.append(x)
        y_data.append(y)
    
    # 转换为tensor
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    
    # 创建baseline数据集
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    
    return baseline_dataset, v, num_classes_dict, target_idx

def load_diamonds_baseline_dataset():
    """加载Diamonds数据集，转换为baseline格式"""
    # 加载原始数据集
    dataset_obj, v, num_classes_dict = load_diamonds_reconstruct_dataset()
    
    # 分离输入特征和目标特征
    target_idx = len(v) - 1
    
    # 提取输入特征和目标特征
    x_data = []
    y_data = []
    
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        # 输入特征：除了目标特征的所有特征
        x = sample_x.clone()
        x[target_idx] = 0  # 将目标特征位置设为0
        # 目标：目标特征的值
        y = sample_y[target_idx].unsqueeze(0)
        
        x_data.append(x)
        y_data.append(y)
    
    # 转换为tensor
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    
    # 创建baseline数据集
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    
    return baseline_dataset, v, num_classes_dict, target_idx

def load_diamonds_mixed_baseline_dataset():
    dataset_obj, v, num_classes_dict = load_diamonds_mixed_reconstruct_dataset()
    target_idx = len(v) - 1
    x_data = []
    y_data = []
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        x = sample_x.clone()
        x[target_idx] = 0
        y = sample_y[target_idx].unsqueeze(0)
        x_data.append(x)
        y_data.append(y)
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    return baseline_dataset, v, num_classes_dict, target_idx

def load_housing_baseline_dataset():
    dataset_obj, v, num_classes_dict = load_housing_reconstruct_dataset()
    target_idx = len(v) - 1
    x_data = []
    y_data = []
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        x = sample_x.clone()
        x[target_idx] = 0
        y = sample_y[target_idx].unsqueeze(0)
        x_data.append(x)
        y_data.append(y)
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    return baseline_dataset, v, num_classes_dict, target_idx

def load_elevator_baseline_dataset():
    dataset_obj, v, num_classes_dict = load_elevator_reconstruct_dataset()
    target_idx = len(v) - 1
    x_data = []
    y_data = []
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        x = sample_x.clone()
        x[target_idx] = 0
        y = sample_y[target_idx].unsqueeze(0)
        x_data.append(x)
        y_data.append(y)
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    return baseline_dataset, v, num_classes_dict, target_idx

def load_housesale_baseline_dataset():
    """加载Housesale数据集，转换为baseline格式"""
    # 加载原始数据集
    dataset_obj, v, num_classes_dict = load_housesale_reconstruct_dataset()
    target_idx = len(v) - 1
    
    # 提取输入特征和目标特征
    x_data = []
    y_data = []
    
    for i in range(len(dataset_obj)):
        sample_x, sample_y = dataset_obj[i]
        # 输入特征：除了目标特征的所有特征
        x = sample_x.clone()
        x[target_idx] = 0  # 将目标特征位置设为0
        # 目标：目标特征的值
        y = sample_y[target_idx].unsqueeze(0)
        
        x_data.append(x)
        y_data.append(y)
    
    # 转换为tensor
    x_tensor = torch.stack(x_data)
    y_tensor = torch.stack(y_data)
    
    # 创建baseline数据集
    baseline_dataset = BaselineDataset(x_tensor, y_tensor)
    
    return baseline_dataset, v, num_classes_dict, target_idx 