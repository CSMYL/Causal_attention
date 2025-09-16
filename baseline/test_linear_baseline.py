import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
import logging
import time
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baseline.baseline_datasets import (
    load_creditcard_baseline_dataset,
    load_synthetic_baseline_dataset,
    load_adult_baseline_dataset,
    load_cardio_baseline_dataset,
    load_diamonds_baseline_dataset,
    load_diamonds_mixed_baseline_dataset,
    load_housing_baseline_dataset,
    load_elevator_baseline_dataset,
    load_housesale_baseline_dataset
)

def calculate_causal_effects(data, target_col, feature_cols):
    """
    使用DoWhy计算因果效应
    Args:
        data: DataFrame，包含所有特征和目标
        target_col: 目标列名
        feature_cols: 特征列名列表
    Returns:
        causal_strengths: 每个特征的因果强度（绝对值）
    """
    try:
        import dowhy
        from dowhy import CausalModel
        import networkx as nx
        
        causal_strengths = []
        
        # 对每个特征分别计算因果效应
        for feature in feature_cols:
            # 创建因果图（单个特征到目标）
            edges = [(feature, target_col)]
            causal_graph = nx.DiGraph(edges)
            
            # 创建DoWhy因果模型
            model = CausalModel(
                data=data,
                treatment=[feature],
                outcome=target_col,
                graph=causal_graph
            )
            
            # 识别因果效应
            identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
            
            # 估计因果效应
            estimate = model.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")
            
            # 提取因果效应强度（取绝对值）
            causal_strength = np.abs(estimate.value)
            causal_strengths.append(causal_strength)
        
        return np.array(causal_strengths)
        
    except ImportError:
        print("DoWhy库未安装，使用均匀正则化")
        return np.ones(len(feature_cols))
    except Exception as e:
        print(f"因果效应计算失败: {e}，使用均匀正则化")
        return np.ones(len(feature_cols))

def adaptive_l1_loss(weights, causal_strengths, lambda_l1=0.01, min_strength=0.1, max_strength=10.0):
    """
    基于因果强度的自适应L1正则化
    Args:
        weights: 模型权重 [out_features, in_features]
        causal_strengths: 每个特征的因果强度
        lambda_l1: 基础L1正则化系数
        min_strength: 最小正则化强度
        max_strength: 最大正则化强度
    Returns:
        L1正则化损失值
    """
    # 确保causal_strengths是数组
    if not isinstance(causal_strengths, np.ndarray):
        causal_strengths = np.array(causal_strengths)
    
    # 归一化因果强度到[0, 1]范围
    if len(causal_strengths) > 0:
        normalized_strengths = (causal_strengths - causal_strengths.min()) / (causal_strengths.max() - causal_strengths.min() + 1e-8)
        # 因果强度高 -> 正则化强度低
        regularization_strengths = 1.0 - normalized_strengths
        # 缩放到[min_strength, max_strength]范围
        regularization_strengths = min_strength + (max_strength - min_strength) * regularization_strengths
    else:
        regularization_strengths = np.ones(weights.shape[1])
    
    # 对每个特征应用不同的正则化强度
    l1_norm = torch.sum(torch.abs(weights) * torch.tensor(regularization_strengths, dtype=weights.dtype, device=weights.device))
    return lambda_l1 * l1_norm

def convert_dataset_to_numpy(dataset, v, target_idx):
    all_data = []
    all_targets = []
    for i in range(len(dataset)):
        x, y = dataset[i]
        all_data.append(x.numpy())
        all_targets.append(y.item())
    data_array = np.array(all_data)
    target_array = np.array(all_targets)
    return data_array, target_array

class LinearDataset(Dataset):
    def __init__(self, data, targets, target_idx):
        self.data = data
        self.targets = targets
        self.target_idx = target_idx
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, idx):
        x = self.data[idx]
        # 排除目标特征，只使用输入特征
        input_features = np.concatenate([x[:self.target_idx], x[self.target_idx+1:]])
        y = self.targets[idx]
        return torch.tensor(input_features, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

class LinearBaselineModel(nn.Module):
    """线性回归/逻辑斯特回归模型"""
    def __init__(self, input_dim, is_regression=True):
        super().__init__()
        self.input_dim = input_dim
        self.is_regression = is_regression
        
        # 线性层
        self.linear = nn.Linear(input_dim, 1)
        
        # 初始化权重
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
    
    def forward(self, x):
        return self.linear(x).squeeze(-1)

def custom_l1_loss(weights, lambda_l1=0.01):
    """
    自定义L1正则化损失
    Args:
        weights: 模型权重
        lambda_l1: L1正则化系数
    Returns:
        L1正则化损失值
    """
    l1_norm = torch.sum(torch.abs(weights))
    return lambda_l1 * l1_norm

def test_linear_baseline(dataset="creditcard", gpu_id=-1, 
                        batch_size=64, val_batch_size=64, epochs=20, lr=1e-3,
                        num_workers=4, lambda_l1=0.01):
    torch.manual_seed(42)
    np.random.seed(42)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() and gpu_id >= 0 else 'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    logger.info(f"参数设置: dataset={dataset}, batch_size={batch_size}, epochs={epochs}, lr={lr}, lambda_l1={lambda_l1}")

    # 数据加载
    if dataset.lower() == "creditcard":
        dataset_obj, v, num_classes_dict, target_idx = load_creditcard_baseline_dataset()
        dataset_name = "CreditCard"
    elif dataset.lower() == "synthetic":
        dataset_obj, v, num_classes_dict, target_idx = load_synthetic_baseline_dataset()
        dataset_name = "Synthetic"
    elif dataset.lower() == "adult":
        dataset_obj, v, num_classes_dict, target_idx = load_adult_baseline_dataset()
        dataset_name = "Adult"
    elif dataset.lower() == "cardio":
        dataset_obj, v, num_classes_dict, target_idx = load_cardio_baseline_dataset()
        dataset_name = "Cardio"
    elif dataset.lower() == "diamonds":
        dataset_obj, v, num_classes_dict, target_idx = load_diamonds_baseline_dataset()
        dataset_name = "Diamonds"
    elif dataset.lower() == "diamonds_mixed":
        dataset_obj, v, num_classes_dict, target_idx = load_diamonds_mixed_baseline_dataset()
        dataset_name = "DiamondsMixed"
    elif dataset.lower() == "housing":
        dataset_obj, v, num_classes_dict, target_idx = load_housing_baseline_dataset()
        dataset_name = "Housing"
    elif dataset.lower() == "elevator":
        dataset_obj, v, num_classes_dict, target_idx = load_elevator_baseline_dataset()
        dataset_name = "Elevator"
    elif dataset.lower() == "housesale":
        dataset_obj, v, num_classes_dict, target_idx = load_housesale_baseline_dataset()
        dataset_name = "Housesale"
    else:
        raise ValueError(f"不支持的数据集: {dataset}")

    if not isinstance(v, torch.Tensor):
        v = torch.tensor(v)

    logger.info(f"数据集: {dataset_name}, 大小: {len(dataset_obj)}")
    logger.info(f"特征类型: {v}, 目标索引: {target_idx}")

    total_size = len(dataset_obj)
    train_test_split_idx = int(0.8 * total_size)
    train_and_val_dataset = torch.utils.data.Subset(dataset_obj, range(0, train_test_split_idx))
    test_dataset = torch.utils.data.Subset(dataset_obj, range(train_test_split_idx, total_size))
    train_val_size = len(train_and_val_dataset)
    val_size = int(0.2 * train_val_size)
    train_size = train_val_size - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_and_val_dataset, [train_size, val_size])
    logger.info(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}, 测试集: {len(test_dataset)}")

    # 判断任务类型
    is_regression = v[target_idx] == 0
    task_type = "regression" if is_regression else "classification"
    logger.info(f"任务类型: {task_type}")

    # 转为numpy
    train_data, train_targets = convert_dataset_to_numpy(train_dataset, v, target_idx)
    val_data, val_targets = convert_dataset_to_numpy(val_dataset, v, target_idx)
    test_data, test_targets = convert_dataset_to_numpy(test_dataset, v, target_idx)

    # 计算因果效应
    print("计算因果效应...")
    # 创建DataFrame用于DoWhy
    feature_cols = [f"feature_{i}" for i in range(len(v)) if i != target_idx]
    target_col = f"feature_{target_idx}"
    
    # 合并训练数据
    all_data = np.concatenate([train_data, val_data, test_data], axis=0)
    all_targets = np.concatenate([train_targets, val_targets, test_targets], axis=0)
    
    # 创建完整数据集
    df = pd.DataFrame(all_data, columns=[f"feature_{i}" for i in range(len(v))])
    df[target_col] = all_targets
    
    # 计算因果效应
    causal_strengths = calculate_causal_effects(df, target_col, feature_cols)
    print(f"因果效应强度向量: {causal_strengths}")
    print(f"因果效应强度范围: [{causal_strengths.min():.6f}, {causal_strengths.max():.6f}]")
    print(f"因果效应强度均值: {causal_strengths.mean():.6f}")
    print(f"因果效应强度标准差: {causal_strengths.std():.6f}")
    
    # 显示每个特征的因果效应
    print("每个特征的因果效应权重:")
    for i, strength in enumerate(causal_strengths):
        print(f"  特征{i}: {strength:.6f}")

    train_ds = LinearDataset(train_data, train_targets, target_idx)
    val_ds = LinearDataset(val_data, val_targets, target_idx)
    test_ds = LinearDataset(test_data, test_targets, target_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=val_batch_size, shuffle=False, num_workers=num_workers)

    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"使用GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        logger.info("GPU不可用，使用CPU")

    # 计算输入特征维度（排除目标特征）
    input_dim = len(v) - 1  # 总特征数减去目标特征
    logger.info(f"输入特征维度: {input_dim}")

    # 模型
    model = LinearBaselineModel(input_dim, is_regression).to(device)

    # 计算并展示模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Linear模型总参数量: {total_params:,}")
    logger.info(f"Linear可训练参数量: {trainable_params:,}")
    logger.info(f"Linear模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")

    # 根据任务类型选择损失函数
    if is_regression:
        criterion = nn.MSELoss()
    else:
        criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    def evaluate(loader):
        model.eval()
        all_labels, all_predictions = [], []
        infer_start = time.time()
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                preds = model(x)
                all_labels.append(y.cpu().numpy())
                all_predictions.append(preds.cpu().numpy())
        infer_end = time.time()
        infer_time = infer_end - infer_start
        num_samples = len(loader.dataset)
        logger.info(f"推理总耗时: {infer_time:.2f} 秒，平均每样本: {infer_time/num_samples:.4f} 秒")
        all_labels = np.concatenate(all_labels)
        all_predictions = np.concatenate(all_predictions)
        
        if is_regression:
            # 回归任务：计算MSE和R2
            from sklearn.metrics import mean_squared_error, r2_score
            mse = mean_squared_error(all_labels, all_predictions)
            r2 = r2_score(all_labels, all_predictions)
            return mse, r2
        else:
            # 分类任务：计算准确率和AUC
            probs = torch.sigmoid(torch.tensor(all_predictions)).numpy()
            preds = (probs > 0.5).astype(int)
            acc = accuracy_score(all_labels, preds)
            auc = roc_auc_score(all_labels, probs)
            return acc, auc

    best_val_metric = 0
    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            predictions = model(x)
            loss = criterion(predictions, y)
            
            # 添加Caual L1正则化
            l1_loss = adaptive_l1_loss(model.linear.weight, causal_strengths, lambda_l1)
            total_loss = loss + l1_loss
            
            total_loss.backward()
            optimizer.step()
        
        val_metric1, val_metric2 = evaluate(val_loader)
        
        # 训练循环结束
        epoch_end = time.time()
        logger.info(f"Epoch {epoch+1}/{epochs} 耗时: {epoch_end - epoch_start:.2f} 秒")
        
        if is_regression:
            print(f"Epoch {epoch}: val_mse={val_metric1:.4f}, val_r2={val_metric2:.4f}")
            if val_metric2 > best_val_metric:
                best_val_metric = val_metric2
        else:
            print(f"Epoch {epoch}: val_acc={val_metric1:.4f}, val_auc={val_metric2:.4f}")
            if val_metric2 > best_val_metric:
                best_val_metric = val_metric2

    # 测试集评估
    test_metric1, test_metric2 = evaluate(test_loader)
    
    if is_regression:
        print(f"Test MSE: {test_metric1:.4f}, Test R2: {test_metric2:.4f}")
    else:
        print(f"Test acc: {test_metric1:.4f}, Test AUC: {test_metric2:.4f}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Linear Regression/Logistic Regression Baseline')
    parser.add_argument('--dataset', type=str, default='housesale',
                       choices=['creditcard', 'synthetic', 'adult', 'cardio', 'diamonds', 'diamonds_mixed', 'housing', 'elevator', 'housesale'],
                       help='数据集选择')
    parser.add_argument('--gpu_id', type=int, default=-1, 
                       help='GPU编号，-1表示自动选择')
    parser.add_argument('--batch_size', type=int, default=512,
                       help='训练批次大小')
    parser.add_argument('--val_batch_size', type=int, default=512,
                       help='验证批次大小')
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--num_workers', type=int, default=4, 
                       help='数据加载进程数')
    parser.add_argument('--lambda_l1', type=float, default=5e-2,
                       help='L1正则化系数')
    
    args = parser.parse_args()
    
    # 更新函数调用，传入所有参数
    test_linear_baseline(
        dataset=args.dataset,
        gpu_id=args.gpu_id,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        epochs=args.epochs,
        lr=args.lr,
        num_workers=args.num_workers,
        lambda_l1=args.lambda_l1
    ) 