import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from tab_transformer_pytorch import TabTransformer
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

class TabDataset(Dataset):
    def __init__(self, data, targets, cat_idx, cont_idx, target_idx):
        self.data = data
        self.targets = targets
        self.cat_idx = cat_idx
        self.cont_idx = cont_idx
        self.target_idx = target_idx
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, idx):
        x = self.data[idx]
        # 处理类别特征 - 排除目标特征
        if len(self.cat_idx) > 0:
            x_categ = x[self.cat_idx].astype(np.int64)
        else:
            x_categ = np.zeros(1, dtype=np.int64)  # 至少返回一个值
        
        # 处理连续特征 - 排除目标特征
        if len(self.cont_idx) > 0:
            x_cont = x[self.cont_idx].astype(np.float32)
        else:
            x_cont = np.zeros(0, dtype=np.float32)  # 返回空数组，而不是包含默认值的数组
            
        y = self.targets[idx]
        return torch.tensor(x_categ), torch.tensor(x_cont), torch.tensor(y, dtype=torch.float32)

def test_tabtransformer_baseline(dataset="creditcard", d_token=64, n_heads=8, n_blocks=3, gpu_id=-1, 
                                batch_size=512, val_batch_size=1024, epochs=20, lr=1e-3, num_workers=4):
    torch.manual_seed(42)
    np.random.seed(42)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() and gpu_id >= 0 else 'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    logger.info(f"参数设置: dataset={dataset}, d_token={d_token}, n_heads={n_heads}, n_blocks={n_blocks}, batch_size={batch_size}, epochs={epochs}, lr={lr}")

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

    # 特征索引 - 排除目标特征
    cont_idx = (v == 0).nonzero(as_tuple=True)[0]
    cat_idx = (v == 1).nonzero(as_tuple=True)[0]
    
    # 从类别特征中排除目标特征
    cat_idx = cat_idx[cat_idx != target_idx]
    
    num_cont = len(cont_idx)
    num_cat = len(cat_idx)

    logger.info(f"连续特征数量: {num_cont}, 类别特征数量: {num_cat}")
    logger.info(f"连续特征索引: {cont_idx}")
    logger.info(f"类别特征索引: {cat_idx}")
    logger.info(f"目标特征索引: {target_idx}")

    # 统计每个类别特征的唯一值数量
    if num_cat > 0:
        cat_uniques = [num_classes_dict[idx.item()] for idx in cat_idx]
        logger.info(f"类别特征唯一值数量: {cat_uniques}")
    else:
        cat_uniques = [2]  # 如果没有类别特征，至少需要一个默认值
        logger.info("没有类别特征，使用默认值")

    # 判断任务类型
    is_regression = v[target_idx] == 0
    task_type = "regression" if is_regression else "classification"
    logger.info(f"任务类型: {task_type}")

    # 转为numpy
    train_data, train_targets = convert_dataset_to_numpy(train_dataset, v, target_idx)
    val_data, val_targets = convert_dataset_to_numpy(val_dataset, v, target_idx)
    test_data, test_targets = convert_dataset_to_numpy(test_dataset, v, target_idx)

    train_ds = TabDataset(train_data, train_targets, cat_idx, cont_idx, target_idx)
    val_ds = TabDataset(val_data, val_targets, cat_idx, cont_idx, target_idx)
    test_ds = TabDataset(test_data, test_targets, cat_idx, cont_idx, target_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=val_batch_size, shuffle=False, num_workers=num_workers)


    # 计算连续特征的均值和标准差用于归一化
    if num_cont > 0:
        cont_data = train_data[:, cont_idx]
        cont_mean = np.mean(cont_data, axis=0)
        cont_std = np.std(cont_data, axis=0)
        # 防止除零，确保标准差不为0
        cont_std = np.where(cont_std == 0, 1.0, cont_std)
        cont_mean_std = torch.tensor(np.stack([cont_mean, cont_std], axis=1), dtype=torch.float32)
        logger.info(f"连续特征归一化 - 均值范围: [{cont_mean.min():.4f}, {cont_mean.max():.4f}]")
        logger.info(f"连续特征归一化 - 标准差范围: [{cont_std.min():.4f}, {cont_std.max():.4f}]")
    else:
        cont_mean_std = torch.randn(0, 2)  # 没有连续特征时使用空张量

    # 检查训练数据是否包含NaN
    if np.isnan(train_data).any():
        logger.warning("训练数据包含NaN值！")
        train_data = np.nan_to_num(train_data, nan=0.0)
    if np.isnan(val_data).any():
        logger.warning("验证数据包含NaN值！")
        val_data = np.nan_to_num(val_data, nan=0.0)
    if np.isnan(test_data).any():
        logger.warning("测试数据包含NaN值！")
        test_data = np.nan_to_num(test_data, nan=0.0)

    # 模型
    model = TabTransformer(
        categories=tuple(cat_uniques),
        num_continuous=num_cont,  # 当没有连续特征时为0
        dim=d_token,
        dim_out=1,  # 回归和分类都输出1个值
        depth=n_blocks,
        heads=n_heads,
        attn_dropout=0.1,
        ff_dropout=0.1,
        mlp_hidden_mults=(4, 2),
        mlp_act=nn.ReLU(),
        continuous_mean_std=cont_mean_std if num_cont > 0 else None  # 没有连续特征时不传递此参数
    ).to(device)

    # 计算并展示模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"TabTransformer模型总参数量: {total_params:,}")
    logger.info(f"TabTransformer可训练参数量: {trainable_params:,}")
    logger.info(f"TabTransformer模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")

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
            for x_categ, x_cont, y in loader:
                x_categ, x_cont, y = x_categ.to(device), x_cont.to(device), y.to(device)
                preds = model(x_categ, x_cont).squeeze(-1)
                all_labels.append(y.cpu().numpy())
                all_predictions.append(preds.cpu().numpy())
        infer_end = time.time()
        infer_time = infer_end - infer_start
        num_samples = len(loader.dataset)
        logger.info(f"推理总耗时: {infer_time:.2f} 秒，平均每样本: {infer_time/num_samples:.4f} 秒")
        all_labels = np.concatenate(all_labels)
        all_predictions = np.concatenate(all_predictions)
        
        # 最终检查
        if np.isnan(all_predictions).any():
            logger.warning("最终预测结果包含NaN，使用0替换")
            all_predictions = np.nan_to_num(all_predictions, nan=0.0)
        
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
        for x_categ, x_cont, y in train_loader:
            x_categ, x_cont, y = x_categ.to(device), x_cont.to(device), y.to(device)
            optimizer.zero_grad()
            predictions = model(x_categ, x_cont).squeeze(-1)
            
            # 检查预测值是否包含NaN
            if torch.isnan(predictions).any():
                logger.warning(f"Epoch {epoch+1}/{epochs}: 预测值包含NaN，跳过此batch")
                continue
                
            loss = criterion(predictions, y)
            
            # 检查损失值是否包含NaN
            if torch.isnan(loss):
                logger.warning(f"Epoch {epoch+1}/{epochs}: 损失值为NaN，跳过此batch")
                continue
                
            loss.backward()
            
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
        
        val_metric1, val_metric2 = evaluate(val_loader)
        
        # 训练循环结束
        epoch_end = time.time()
        logger.info(f"Epoch {epoch+1}/{epochs} 耗时: {epoch_end - epoch_start:.2f} 秒")
        
        if is_regression:
            print(f"Epoch {epoch+1}: val_mse={val_metric1:.4f}, val_r2={val_metric2:.4f}")
            # 对于回归任务，R2越高越好
            if val_metric2 > best_val_metric:
                best_val_metric = val_metric2
                torch.save(model.state_dict(), "best_tabtransformer.pth")
        else:
            print(f"Epoch {epoch+1}: val_acc={val_metric1:.4f}, val_auc={val_metric2:.4f}")
            # 对于分类任务，AUC越高越好
            if val_metric2 > best_val_metric:
                best_val_metric = val_metric2
                torch.save(model.state_dict(), "best_tabtransformer.pth")

    # 测试集评估
    model.load_state_dict(torch.load("best_tabtransformer.pth"))
    test_metric1, test_metric2 = evaluate(test_loader)
    
    if is_regression:
        print(f"Test MSE: {test_metric1:.4f}, Test R2: {test_metric2:.4f}")
    else:
        print(f"Test acc: {test_metric1:.4f}, Test AUC: {test_metric2:.4f}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TabTransformer Baseline')
    parser.add_argument('--dataset', type=str, default='housesale',
                       choices=['creditcard', 'synthetic', 'adult', 'cardio', 'diamonds', 'diamonds_mixed', 'housing', 'elevator', 'housesale'],
                       help='数据集选择')
    parser.add_argument('--d_token', type=int, default=64, 
                       help='Token维度/嵌入维度')
    parser.add_argument('--n_heads', type=int, default=8, 
                       help='注意力头数')
    parser.add_argument('--n_blocks', type=int, default=3, 
                       help='Transformer块数')
    parser.add_argument('--gpu_id', type=int, default=-1, 
                       help='GPU编号，-1表示自动选择')
    parser.add_argument('--batch_size', type=int, default=512, 
                       help='训练批次大小')
    parser.add_argument('--val_batch_size', type=int, default=1024, 
                       help='验证批次大小')
    parser.add_argument('--epochs', type=int, default=30,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-3, 
                       help='学习率')
    parser.add_argument('--num_workers', type=int, default=4, 
                       help='数据加载进程数')
    
    args = parser.parse_args()
    
    # 更新函数调用，传入所有参数
    test_tabtransformer_baseline(
        dataset=args.dataset,
        d_token=args.d_token,
        n_heads=args.n_heads,
        n_blocks=args.n_blocks,
        gpu_id=args.gpu_id,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        epochs=args.epochs,
        lr=args.lr,
        num_workers=args.num_workers
    ) 