import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.causal_attention_msk_model import CausalAttentionMskModel
from datasets.creditcard_dataset import load_creditcard_reconstruct_dataset
from datasets.synthetic_dataset import load_synthetic_reconstruct_dataset
from datasets.adult_dataset import load_adult_reconstruct_dataset
from datasets.cardio_dataset import load_cardio_reconstruct_dataset
from datasets.diamonds_dataset import load_diamonds_reconstruct_dataset
from datasets.diamonds_mixed_dataset import load_diamonds_mixed_reconstruct_dataset
from datasets.housing_dataset import load_housing_reconstruct_dataset
from datasets.elevator_dataset import load_elevator_reconstruct_dataset
from datasets.housesale_dataset import load_housesale_reconstruct_dataset
from torch.utils.data import DataLoader, random_split
# 默认导入train_msk_model，但可以通过参数动态选择
from utils.train_msk_utils import train_msk_model
import logging
import matplotlib.pyplot as plt
import torch.nn.functional as F
import numpy as np
from models.mask_generators import MaskGenerator, GumbelSoftmaxMaskGenerator, SigmoidMaskGenerator
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import argparse

print(f"PyTorch版本: {torch.__version__}")

# 使用不同版本的模型
def get_model_class(model_source="models.causal_attention_msk_model"):
    """
    根据model_source动态导入模型类
    
    Args:
        model_source: 模型模块路径，默认为"models.causal_attention_msk_model"
    
    Returns:
        模型类
    """
    try:
        # 动态导入模块，类名固定为CausalAttentionMskModel
        module = __import__(model_source, fromlist=['CausalAttentionMskModel'])
        return getattr(module, 'CausalAttentionMskModel')
    except ImportError as e:
        raise ImportError(f"无法导入模型模块 {model_source}: {e}")
    except AttributeError as e:
        raise AttributeError(f"模块 {model_source} 中没有找到CausalAttentionMskModel类: {e}")

def get_train_function(train_source="utils.train_msk_utils"):
    """
    根据train_source动态导入训练函数
    
    Args:
        train_source: 训练模块路径，默认为"utils.train_msk_utils"
    
    Returns:
        训练函数
    """
    try:
        # 动态导入模块，函数名固定为train_msk_model
        module = __import__(train_source, fromlist=['train_msk_model'])
        return getattr(module, 'train_msk_model')
    except ImportError as e:
        raise ImportError(f"无法导入训练模块 {train_source}: {e}")
    except AttributeError as e:
        raise AttributeError(f"模块 {train_source} 中没有找到train_msk_model函数: {e}")


def evaluate_prediction_accuracy(model, data_loader, target_idx, device, v=None):
    """
    评估预测准确率（支持分类和回归）
    
    Args:
        model: 训练好的模型
        data_loader: 数据加载器
        target_idx: 目标特征索引
        device: 设备
        v: 特征类型向量，用于判断目标特征类型
    
    Returns:
        dict: 包含各种评估指标
    """
    model.eval()
    all_targets = []
    all_predictions = []
    all_pred_probs = []  # 存储预测概率用于AUC计算
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            # 测试时使用MSK embedding，传递target_idx确保目标列被mask
            outputs, prediction, mask = model(data, task_type='prediction', target_idx=target_idx)
            pred = prediction.squeeze(-1)
            
            # 根据目标特征类型处理预测结果
            if v is not None and target_idx < len(v):
                target_type = v[target_idx]
                if target_type == 0:  # 数值型特征
                    # 回归任务，直接使用预测值
                    pred_values = pred
                    pred_labels = pred  # 回归任务没有标签概念
                else:  # 分类特征
                    # 分类任务
                    if pred.dim() > 1 and pred.size(-1) > 1:
                        # 多分类情况，取正类的概率
                        pred_probs = torch.softmax(pred, dim=-1)[:, 1]  # 取类别1的概率
                        pred_labels = pred.argmax(dim=-1)
                    else:
                        # 二分类情况，使用sigmoid（与训练时的BCEWithLogitsLoss对应）
                        pred_probs = torch.sigmoid(pred)
                        pred_labels = (pred_probs > 0.5).long().view(-1)
            else:
                # 默认按分类处理（向后兼容）
                if pred.dim() > 1 and pred.size(-1) > 1:
                    pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                    pred_labels = pred.argmax(dim=-1)
                else:
                    # 二分类情况，使用sigmoid
                    pred_probs = torch.sigmoid(pred)
                    pred_labels = (pred_probs > 0.5).long().view(-1)
            
            # 存储结果
            if v is not None and target_idx < len(v) and v[target_idx] == 0:
                # 数值型特征
                all_pred_probs.extend(pred_values.detach().cpu().numpy())
                all_predictions.extend(pred_values.detach().cpu().numpy())
            else:
                # 分类特征
                all_pred_probs.extend(pred_probs.detach().cpu().numpy())
                all_predictions.extend(pred_labels.detach().cpu().numpy())
            
            all_targets.extend(target[:, target_idx].cpu().numpy())
    
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)
    all_pred_probs = np.array(all_pred_probs)
    
    # 根据目标特征类型计算不同的评估指标
    if v is not None and target_idx < len(v) and v[target_idx] == 0:
        # 数值型特征 - 回归任务
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        mse = mean_squared_error(all_targets, all_predictions)
        mae = mean_absolute_error(all_targets, all_predictions)
        r2 = r2_score(all_targets, all_predictions)
        rmse = np.sqrt(mse)
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': rmse
        }
    else:
        # 分类特征 - 分类任务
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='binary'
        )
        accuracy = accuracy_score(all_targets, all_predictions)
        
        # 计算AUC（二分类）
        try:
            auc = roc_auc_score(all_targets, all_pred_probs)
        except Exception:
            auc = 0.0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc
        }

def test_causal_attention_msk_model(prefix="", dataset="creditcard", num_heads=4, num_layers=1, gpu_id=-1,
                                   learning_rate=1e-4, weight_decay=1e-5, num_epochs=100, patience=10,
                                   alpha=1.0, beta=1.0, regression_weight=1.0,
                                   recon_update_strategy=(4, 5, 0), pred_update_strategy=(4, 5, 0),
                                   optimizer_name='adam', scheduler_name='reduce_on_plateau',
                                   d_model=64, dropout=0.1, batch_size=128, binary_mask_path=None, 
                                   model_source="models.causal_attention_msk_model", train_source="utils.train_msk_utils",
                                   seed=42):
    """
    测试因果注意力MSK模型
    
    Args:
        prefix (str): 结果文件的前缀，用于区分不同的实验
        dataset (str): 数据集选择，支持 "creditcard" 或 "synthetic"
    """
    # 设置随机种子，确保结果可复现
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 设置设备
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{gpu_id}' if gpu_id >= 0 else 'cuda')
        # 设置默认GPU
        if gpu_id >= 0:
            torch.cuda.set_device(gpu_id)
    else:
        device = torch.device('cpu')
    logger.info(f"使用设备: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU数量: {torch.cuda.device_count()}")
        logger.info(f"当前GPU: {torch.cuda.current_device()}")
        logger.info(f"GPU名称: {torch.cuda.get_device_name()}")
    
    # 根据参数选择数据集
    logger.info(f"加载数据集: {dataset}")
    if dataset.lower() == "creditcard":
        dataset_obj, v, num_classes_dict = load_creditcard_reconstruct_dataset()
        dataset_name = "CreditCard"
    elif dataset.lower() == "synthetic":
        dataset_obj, v, num_classes_dict = load_synthetic_reconstruct_dataset()
        dataset_name = "Synthetic"
    elif dataset.lower() == "adult":
        dataset_obj, v, num_classes_dict = load_adult_reconstruct_dataset()
        dataset_name = "Adult"
    elif dataset.lower() == "cardio":
        dataset_obj, v, num_classes_dict = load_cardio_reconstruct_dataset()
        dataset_name = "Cardio"
    elif dataset.lower() == "diamonds":
        dataset_obj, v, num_classes_dict = load_diamonds_reconstruct_dataset()
        dataset_name = "Diamonds"
    elif dataset.lower() == "diamonds_mixed":
        dataset_obj, v, num_classes_dict = load_diamonds_mixed_reconstruct_dataset()
        dataset_name = "DiamondsMixed"
    elif dataset.lower() == "housing":
        dataset_obj, v, num_classes_dict = load_housing_reconstruct_dataset()
        dataset_name = "Housing"
    elif dataset.lower() == "elevator":
        dataset_obj, v, num_classes_dict = load_elevator_reconstruct_dataset()
        dataset_name = "Elevator"
    elif dataset.lower() == "housesale":
        dataset_obj, v, num_classes_dict = load_housesale_reconstruct_dataset()
        dataset_name = "Housesale"
    else:
        raise ValueError(f"不支持的数据集: {dataset}，支持的数据集: creditcard, synthetic, adult, cardio, diamonds, diamonds_mixed, housing, elevator, housesale")
    
    # 确保v是torch.Tensor类型并移到正确的设备上
    if not isinstance(v, torch.Tensor):
        v = torch.tensor(v)
    v = v.to(device)
    
    # 打印数据集信息
    logger.info(f"数据集: {dataset_name}")
    logger.info(f"数据集大小: {len(dataset_obj)}")
    logger.info(f"特征类型向量 v: {v}")
    logger.info(f"v的形状: {v.shape}")
    logger.info(f"分类特征类别数: {num_classes_dict}")
    
    # 获取一个样本查看维度
    sample_x, sample_y = dataset_obj[0]
    logger.info(f"样本输入形状: {sample_x.shape}")
    logger.info(f"样本目标形状: {sample_y.shape}")
    
    # 确定预测目标（最后一列）
    target_idx = len(v) - 1  # 最后一列是预测目标
    logger.info(f"预测目标索引: {target_idx}")
    
    # 第一步：按8:2比例顺序划分训练集和测试集
    total_size = len(dataset_obj)
    train_test_split_idx = int(0.8 * total_size)
    
    # 按顺序截取：前80%为训练集，后20%为测试集
    train_and_val_dataset = torch.utils.data.Subset(dataset_obj, range(0, train_test_split_idx))
    test_dataset = torch.utils.data.Subset(dataset_obj, range(train_test_split_idx, total_size))
    
    # 第二步：从训练集中随机取20%作为验证集
    train_val_size = len(train_and_val_dataset)
    val_size = int(0.2 * train_val_size)
    train_size = train_val_size - val_size
    
    train_dataset, val_dataset = random_split(train_and_val_dataset, [train_size, val_size])
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    logger.info(f"原始数据集大小: {total_size}")
    logger.info(f"训练集大小: {len(train_dataset)} ({len(train_dataset)/total_size*100:.1f}%)")
    logger.info(f"验证集大小: {len(val_dataset)} ({len(val_dataset)/total_size*100:.1f}%)")
    logger.info(f"测试集大小: {len(test_dataset)} ({len(test_dataset)/total_size*100:.1f}%)")
    logger.info(f"训练+验证集大小: {len(train_dataset) + len(val_dataset)} ({(len(train_dataset) + len(val_dataset))/total_size*100:.1f}%)")
    
    # 初始化mask生成器
    logger.info("\n初始化mask生成器...")
    mask_generator = SigmoidMaskGenerator(
        num_features=len(v),
        initial_threshold=0.2,
        final_threshold=0.2,
        threshold_multiplier=1.1
    ).to(device)
    
    # 动态导入模型类
    logger.info(f"\n从 {model_source} 导入模型类...")
    ModelClass = get_model_class(model_source)
    
    # 动态导入训练函数
    logger.info(f"\n从 {train_source} 导入训练函数...")
    train_function = get_train_function(train_source)
    
    # 初始化模型
    logger.info("\n初始化因果注意力MSK模型...")
    model = ModelClass(
        v=v,  # 特征类型向量
        num_classes_dict=num_classes_dict,
        d_model=d_model,
        num_heads=num_heads,  # 使用传入的参数
        num_layers=num_layers,  # 使用传入的参数
        dropout=dropout,
        share_embedding=True,
        mask_generator=mask_generator,
        target_idx=target_idx
    ).to(device)
    
    logger.info(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"多头注意力头数: {num_heads}")
    logger.info(f"Transformer层数: {num_layers}")
    
    # 训练模型
    logger.info("\n开始训练模型...")
    trained_model = train_function(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        v=v,
        num_classes_dict=num_classes_dict,
        test_loader=test_loader,  # 添加测试集参数
        # 预测相关参数
        prediction_idx=target_idx,
        # 训练参数
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_epochs=num_epochs,
        patience=patience,
        # 损失权重参数
        alpha=alpha,
        beta=beta,
        regression_weight=regression_weight,
        # 更新策略参数
        recon_update_strategy=recon_update_strategy,
        pred_update_strategy=pred_update_strategy,
        # 优化器参数
        optimizer_name=optimizer_name,
        scheduler_name=scheduler_name,
        # 其他参数
        device=device,
        save_dir=f'checkpoints_causal_msk_{prefix}' if prefix else 'checkpoints_causal_msk',  # 保存模型到新目录
        log_interval=100,
        binary_mask_path=binary_mask_path
    )
    
    # 评估模型性能
    logger.info("\n评估模型性能...")
    
    # 判断任务类型
    is_regression = v is not None and target_idx < len(v) and v[target_idx] == 0
    task_type = "回归任务" if is_regression else "分类任务"
    logger.info(f"任务类型: {task_type}")
    
    # 训练集评估
    train_metrics = evaluate_prediction_accuracy(trained_model, train_loader, target_idx, device, v)
    logger.info(f"训练集性能:")
    if is_regression:
        logger.info(f"  MSE: {train_metrics['mse']:.4f}")
        logger.info(f"  MAE: {train_metrics['mae']:.4f}")
        logger.info(f"  R²: {train_metrics['r2']:.4f}")
        logger.info(f"  RMSE: {train_metrics['rmse']:.4f}")
    else:
        logger.info(f"  准确率: {train_metrics['accuracy']:.4f}")
        logger.info(f"  精确率: {train_metrics['precision']:.4f}")
        logger.info(f"  召回率: {train_metrics['recall']:.4f}")
        logger.info(f"  F1分数: {train_metrics['f1_score']:.4f}")
        logger.info(f"  AUC: {train_metrics['auc']:.4f}")
    
    # 验证集评估
    val_metrics = evaluate_prediction_accuracy(trained_model, val_loader, target_idx, device, v)
    logger.info(f"验证集性能:")
    if is_regression:
        logger.info(f"  MSE: {val_metrics['mse']:.4f}")
        logger.info(f"  MAE: {val_metrics['mae']:.4f}")
        logger.info(f"  R²: {val_metrics['r2']:.4f}")
        logger.info(f"  RMSE: {val_metrics['rmse']:.4f}")
    else:
        logger.info(f"  准确率: {val_metrics['accuracy']:.4f}")
        logger.info(f"  精确率: {val_metrics['precision']:.4f}")
        logger.info(f"  召回率: {val_metrics['recall']:.4f}")
        logger.info(f"  F1分数: {val_metrics['f1_score']:.4f}")
        logger.info(f"  AUC: {val_metrics['auc']:.4f}")
    
    # 测试集评估（最终性能评估）
    test_metrics = evaluate_prediction_accuracy(trained_model, test_loader, target_idx, device, v)
    logger.info(f"测试集性能（最终评估）:")
    if is_regression:
        logger.info(f"  MSE: {test_metrics['mse']:.4f}")
        logger.info(f"  MAE: {test_metrics['mae']:.4f}")
        logger.info(f"  R²: {test_metrics['r2']:.4f}")
        logger.info(f"  RMSE: {test_metrics['rmse']:.4f}")
    else:
        logger.info(f"  准确率: {test_metrics['accuracy']:.4f}")
        logger.info(f"  精确率: {test_metrics['precision']:.4f}")
        logger.info(f"  召回率: {test_metrics['recall']:.4f}")
        logger.info(f"  F1分数: {test_metrics['f1_score']:.4f}")
        logger.info(f"  AUC: {test_metrics['auc']:.4f}")
    
    # 构建文件名（添加前缀）
    mask_filename = f"{prefix}_causal_attention_msk_mask.png" if prefix else "causal_attention_msk_mask.png"
    results_filename = f"{prefix}_causal_attention_msk_results.txt" if prefix else "causal_attention_msk_results.txt"
    
    # 获取最终的因果mask
    causal_mask = trained_model.get_causal_mask()
    
    logger.info(f"\n掩码矩阵稀疏度: {(causal_mask > 0.5).mean():.2f}")
    logger.info(f"掩码矩阵示例:\n{causal_mask[:5, :5]}")
    
    # 保存掩码矩阵可视化
    plt.figure(figsize=(10, 8))
    plt.imshow(causal_mask, cmap='viridis')
    plt.colorbar()
    plt.title(f'因果掩码矩阵 (MSK版本) - {dataset_name}')
    plt.xlabel('特征索引')
    plt.ylabel('特征索引')
    plt.savefig(mask_filename)
    plt.close()
    
    # 保存评估结果
    results = {
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'causal_mask_sparsity': (causal_mask > 0.5).mean(),
        'target_idx': target_idx,
        'model_config': {
            'd_model': d_model,
            'num_heads': num_heads,
            'num_layers': num_layers,
            'dropout': dropout,
            'share_embedding': True
        },
        'dataset': dataset_name,
        'prefix': prefix
    }
    
    logger.info(f"\n最终结果总结:")
    if is_regression:
        logger.info(f"验证集MSE: {val_metrics['mse']:.4f}")
        logger.info(f"验证集R²: {val_metrics['r2']:.4f}")
        logger.info(f"测试集MSE（最终评估）: {test_metrics['mse']:.4f}")
        logger.info(f"测试集R²（最终评估）: {test_metrics['r2']:.4f}")
    else:
        logger.info(f"验证集准确率: {val_metrics['accuracy']:.4f}")
        logger.info(f"验证集AUC: {val_metrics['auc']:.4f}")
        logger.info(f"测试集准确率（最终评估）: {test_metrics['accuracy']:.4f}")
        logger.info(f"测试集AUC（最终评估）: {test_metrics['auc']:.4f}")
    logger.info(f"因果掩码稀疏度: {(causal_mask > 0.5).mean():.4f}")
    
    # 保存最终结果到文件
    with open(results_filename, 'w', encoding='utf-8') as f:
        f.write(f"因果注意力MSK模型评估结果 - {dataset_name}\n")
        f.write("=" * 50 + "\n")
        f.write(f"实验前缀: {prefix if prefix else '无'}\n")
        f.write(f"数据集: {dataset_name}\n")
        f.write(f"任务类型: {task_type}\n")
        f.write(f"数据集划分方式:\n")
        f.write(f"  1. 按8:2比例顺序划分训练集和测试集\n")
        f.write(f"  2. 从训练集中随机取20%作为验证集\n\n")
        f.write(f"原始数据集大小: {total_size}\n")
        f.write(f"训练集大小: {len(train_dataset)} ({len(train_dataset)/total_size*100:.1f}%)\n")
        f.write(f"验证集大小: {len(val_dataset)} ({len(val_dataset)/total_size*100:.1f}%)\n")
        f.write(f"测试集大小: {len(test_dataset)} ({len(test_dataset)/total_size*100:.1f}%)\n\n")
        
        f.write("训练集性能:\n")
        for metric, value in train_metrics.items():
            f.write(f"  {metric}: {value:.4f}\n")
        f.write("\n验证集性能:\n")
        for metric, value in val_metrics.items():
            f.write(f"  {metric}: {value:.4f}\n")
        f.write("\n测试集性能（最终评估）:\n")
        for metric, value in test_metrics.items():
            f.write(f"  {metric}: {value:.4f}\n")
        f.write(f"\n因果掩码稀疏度: {(causal_mask > 0.5).mean():.4f}\n")
    
    logger.info(f"\n详细结果已保存到: {results_filename}")
    
    return results

if __name__ == "__main__":
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='Causal attention MSK测试')
    
    # 基本参数
    parser.add_argument('--prefix', type=str, default='', 
                       help='结果文件的前缀，用于区分不同的实验（默认：无前缀）')
    parser.add_argument('--dataset', type=str, default='housesale',
                       choices=['creditcard', 'synthetic', 'adult', 'cardio', 'diamonds', 'diamonds_mixed', 'housing', 'elevator', 'housesale'],
                       help='选择数据集：creditcard, synthetic, adult, cardio, diamonds, diamonds_mixed, housing, elevator, housesale（默认：diamonds）')
    parser.add_argument('--gpu_id', type=int, default=-1, 
                       help='指定GPU编号，-1表示使用默认GPU，-2表示强制使用CPU（默认：-1）')
    
    # 模型架构参数
    parser.add_argument('--d_model', type=int, default=64,
                       help='模型维度（默认：64）')
    parser.add_argument('--num_heads', type=int, default=4, 
                       help='多头注意力的头数（默认：4）')
    parser.add_argument('--num_layers', type=int, default=1, 
                       help='Transformer层数（默认：1）')
    parser.add_argument('--dropout', type=float, default=0.1, 
                       help='Dropout率（默认：0.1）')
    
    # 训练参数
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='学习率（默认：1e-3）')
    parser.add_argument('--weight_decay', type=float, default=1e-5, 
                       help='权重衰减（默认：1e-5）')
    parser.add_argument('--num_epochs', type=int, default=100, 
                       help='训练轮数（默认：100）')
    parser.add_argument('--patience', type=int, default=100,
                       help='早停耐心值（默认：10）')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='批次大小（默认：32）')
    
    # 优化器参数
    parser.add_argument('--optimizer', type=str, default='adam', 
                       choices=['adam', 'sgd'],
                       help='优化器选择：adam, sgd（默认：adam）')
    parser.add_argument('--scheduler', type=str, default='reduce_on_plateau', 
                       choices=['reduce_on_plateau', 'cosine'],
                       help='学习率调度器：reduce_on_plateau, cosine（默认：reduce_on_plateau）')
    
    # 损失权重参数
    parser.add_argument('--alpha', type=float, default= 1,
                       help='重建损失权重（默认：1.0）')
    parser.add_argument('--beta', type=float, default=0.001,
                       help='稀疏性和DAG损失权重（默认：1.0）')
    parser.add_argument('--regression_weight', type=float, default=5.0,
                       help='回归任务损失权重，用于平衡回归和分类任务的量纲差距（默认：1.0）')
    
    # 更新策略参数
    parser.add_argument('--recon_update_strategy', nargs=3, type=int, default=[2, 10, 1],
                       help='reconstruction链路更新策略 (num interval offset)（默认：[4, 5, 0]）')
    parser.add_argument('--pred_update_strategy', nargs=3, type=int, default=[8, 10, 0],
                       help='prediction链路更新策略 (num interval offset)（默认：[4, 5, 0]）')
    
    # 存储参数
    parser.add_argument('--binary_mask_path', type=str, default=None,
                       help='存储binary_adj的文件路径，如果为None则不存储（默认：None）')
    
    # 模型来源参数
    parser.add_argument('--model_source', type=str, default='models.causal_attention_msk_model',
                       help='模型来源模块路径，例如：models.causal_attention_msk_model（默认：models.causal_attention_msk_model）')
    
    # 训练函数来源参数
    parser.add_argument('--train_source', type=str, default='utils.train_msk_utils',
                       help='训练函数来源模块路径，例如：utils.train_msk_utils（默认：utils.train_msk_utils）')
    
    # 全局随机种子参数
    parser.add_argument('--seed', type=int, default=42, help='全局随机种子（默认：42）')
    
    # 解析命令行参数
    args = parser.parse_args()
    
    print("=" * 60)
    print("Causal Attention MSK Model 实验配置")
    print("=" * 60)
    print(f"实验前缀: {args.prefix if args.prefix else '无'}")
    print(f"数据集: {args.dataset}")
    print(f"GPU编号: {args.gpu_id}")
    print(f"模型来源: {args.model_source}")
    print(f"训练函数来源: {args.train_source}")
    print("-" * 30)
    print("模型架构参数:")
    print(f"  模型维度: {args.d_model}")
    print(f"  多头注意力头数: {args.num_heads}")
    print(f"  Transformer层数: {args.num_layers}")
    print(f"  Dropout率: {args.dropout}")
    print("-" * 30)
    print("训练参数:")
    print(f"  学习率: {args.learning_rate}")
    print(f"  权重衰减: {args.weight_decay}")
    print(f"  训练轮数: {args.num_epochs}")
    print(f"  早停耐心值: {args.patience}")
    print(f"  批次大小: {args.batch_size}")
    print("-" * 30)
    print("优化器参数:")
    print(f"  优化器: {args.optimizer}")
    print(f"  调度器: {args.scheduler}")
    print("-" * 30)
    print("损失权重参数:")
    print(f"  重建损失权重 (alpha): {args.alpha}")
    print(f"  稀疏性和DAG损失权重 (beta): {args.beta}")
    print(f"  回归任务损失权重: {args.regression_weight}")
    print("-" * 30)
    print("更新策略参数:")
    print(f"  Reconstruction链路更新策略: {args.recon_update_strategy}")
    print(f"  Prediction链路更新策略: {args.pred_update_strategy}")
    print("=" * 60)
    
    # 运行测试
    seed = args.seed
    results = test_causal_attention_msk_model(
        prefix=args.prefix, 
        dataset=args.dataset, 
        num_heads=args.num_heads, 
        num_layers=args.num_layers,
        gpu_id=args.gpu_id,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        patience=args.patience,
        alpha=args.alpha,
        beta=args.beta,
        regression_weight=args.regression_weight,
        recon_update_strategy=tuple(args.recon_update_strategy),
        pred_update_strategy=tuple(args.pred_update_strategy),
        optimizer_name=args.optimizer,
        scheduler_name=args.scheduler,
        d_model=args.d_model,
        dropout=args.dropout,
        batch_size=args.batch_size,
        binary_mask_path=args.binary_mask_path,
        model_source=args.model_source,
        train_source=args.train_source,
        seed=seed
    )
    print("Causal Attention MSK Model test completed!")