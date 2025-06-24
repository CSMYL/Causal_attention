import torch
import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.synthetic_dataset import load_synthetic_reconstruct_dataset
from torch.utils.data import DataLoader

def test_dataset_loading():
    # 加载数据集
    dataset, v, num_classes_dict = load_synthetic_reconstruct_dataset()
    
    # 打印基本信息
    print("数据集大小:", len(dataset))
    print("特征类型向量 v:", v)
    print("分类特征类别数:", num_classes_dict)
    
    # 创建数据加载器，保持原始顺序
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)
    
    # 获取一个批次的数据
    batch_x, batch_y = next(iter(dataloader))
    print("\n批次数据形状:")
    print("x:", batch_x.shape)
    print("y:", batch_y.shape)
    
    # 检查分类特征的值范围
    print("\n检查分类特征的值范围:")
    for idx, num_classes in num_classes_dict.items():
        values = batch_x[:, idx]  # 直接使用原始索引
        min_val = values.min().item()
        max_val = values.max().item()
        print(f"特征 {idx} (类别数: {num_classes}): 值范围 [{min_val}, {max_val}]")
    
    # 检查连续特征的值范围
    print("\n检查连续特征的值范围:")
    for i in range(len(v)):
        if v[i] == 0:  # 连续特征
            values = batch_x[:, i]
            min_val = values.min().item()
            max_val = values.max().item()
            mean_val = values.mean().item()
            std_val = values.std().item()
            print(f"连续特征 {i}: 值范围 [{min_val:.2f}, {max_val:.2f}], 均值: {mean_val:.2f}, 标准差: {std_val:.2f}")

if __name__ == "__main__":
    test_dataset_loading() 