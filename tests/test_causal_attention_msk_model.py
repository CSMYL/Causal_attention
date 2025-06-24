import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.causal_attention_msk_model import CausalAttentionMskModel
from datasets.creditcard_dataset import load_creditcard_reconstruct_dataset
from datasets.synthetic_dataset import load_synthetic_reconstruct_dataset
from torch.utils.data import DataLoader, random_split
from utils.train_msk_utils import train_msk_model
import logging
import matplotlib.pyplot as plt
import torch.nn.functional as F
import numpy as np
from models.mask_generators import MaskGenerator, GumbelSoftmaxMaskGenerator, SigmoidMaskGenerator
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

print(f"PyTorch版本: {torch.__version__}")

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
                all_pred_probs.extend(pred_values.cpu().numpy())
                all_predictions.extend(pred_values.cpu().numpy())
            else:
                # 分类特征
                all_pred_probs.extend(pred_probs.cpu().numpy())
                all_predictions.extend(pred_labels.cpu().numpy())
            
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

def test_causal_attention_msk_model():
    # 设置随机种子，确保结果可复现
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 加载数据集
    logger.info("加载信用卡数据集...")
    dataset, v, num_classes_dict = load_creditcard_reconstruct_dataset()
    
    # 确保v是torch.Tensor类型并移到正确的设备上
    if not isinstance(v, torch.Tensor):
        v = torch.tensor(v)
    v = v.to(device)
    
    # 打印数据集信息
    logger.info(f"数据集大小: {len(dataset)}")
    logger.info(f"特征类型向量 v: {v}")
    logger.info(f"v的形状: {v.shape}")
    logger.info(f"分类特征类别数: {num_classes_dict}")
    
    # 获取一个样本查看维度
    sample_x, sample_y = dataset[0]
    logger.info(f"样本输入形状: {sample_x.shape}")
    logger.info(f"样本目标形状: {sample_y.shape}")
    
    # 确定预测目标（最后一列）
    target_idx = len(v) - 1  # 最后一列是预测目标
    logger.info(f"预测目标索引: {target_idx}")
    
    # 第一步：按8:2比例顺序划分训练集和测试集
    total_size = len(dataset)
    train_test_split_idx = int(0.8 * total_size)
    
    # 按顺序截取：前80%为训练集，后20%为测试集
    train_and_val_dataset = torch.utils.data.Subset(dataset, range(0, train_test_split_idx))
    test_dataset = torch.utils.data.Subset(dataset, range(train_test_split_idx, total_size))
    
    # 第二步：从训练集中随机取20%作为验证集
    train_val_size = len(train_and_val_dataset)
    val_size = int(0.2 * train_val_size)
    train_size = train_val_size - val_size
    
    train_dataset, val_dataset = random_split(train_and_val_dataset, [train_size, val_size])
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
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
    )
    
    # 初始化模型
    logger.info("\n初始化因果注意力MSK模型...")
    model = CausalAttentionMskModel(
        v=v,  # 特征类型向量
        num_classes_dict=num_classes_dict,  # 分类特征类别数
        d_model=64,  # 隐藏层维度
        dropout=0.1,  # dropout率
        share_embedding=True,  # 是否共享编码器和解码器的参数
        mask_generator=mask_generator  # 使用SigmoidMaskGenerator
    ).to(device)  # 将模型移到正确的设备上
    
    # 训练模型
    logger.info("\n开始训练模型...")
    trained_model, history = train_msk_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        v=v,
        num_classes_dict=num_classes_dict,
        # 预测相关参数
        prediction_idx=target_idx,
        reg_coefficient=0.1,  # 正则化损失系数，可以调节
        # 训练参数
        learning_rate=1e-3,
        weight_decay=1e-5,
        num_epochs=100,
        patience=10,
        # DAG相关参数
        lambda_sparse=5e-4,
        rho=0.001,
        alpha=1,
        # 优化器参数
        optimizer_name='adam',
        scheduler_name='reduce_on_plateau',
        # 其他参数
        device=device,
        save_dir='checkpoints_causal_msk',  # 保存模型到新目录
        log_interval=5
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
    
    # 绘制训练曲线
    plt.figure(figsize=(15, 10))
    
    # 损失曲线
    plt.subplot(2, 3, 1)
    plt.plot(history['train_loss'], label='训练总损失')
    plt.plot(history['val_loss'], label='验证总损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('总损失曲线')
    plt.legend()
    
    # 正则化损失曲线
    plt.subplot(2, 3, 2)
    plt.plot(history['regularization_loss'], label='训练正则化损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('正则化损失曲线')
    plt.legend()
    
    # 预测损失曲线
    plt.subplot(2, 3, 3)
    plt.plot(history['prediction_loss'], label='训练预测损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('预测损失曲线')
    plt.legend()
    
    # 重建损失曲线
    plt.subplot(2, 3, 4)
    plt.plot(history['reconstruction_loss'], label='训练重建损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('重建损失曲线')
    plt.legend()
    
    # 稀疏性损失曲线
    plt.subplot(2, 3, 5)
    plt.plot(history['sparsity_loss'], label='训练稀疏性损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('稀疏性损失曲线')
    plt.legend()
    
    # DAG损失曲线
    plt.subplot(2, 3, 6)
    plt.plot(history['dag_loss'], label='训练DAG损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('DAG损失曲线')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('causal_attention_msk_training_curves.png')
    plt.close()
    
    # 获取最终的因果mask
    causal_mask = trained_model.get_causal_mask()
    
    logger.info(f"\n掩码矩阵稀疏度: {(causal_mask > 0.5).mean():.2f}")
    logger.info(f"掩码矩阵示例:\n{causal_mask[:5, :5]}")
    
    # 保存掩码矩阵可视化
    plt.figure(figsize=(10, 8))
    plt.imshow(causal_mask, cmap='viridis')
    plt.colorbar()
    plt.title('因果掩码矩阵 (MSK版本)')
    plt.xlabel('特征索引')
    plt.ylabel('特征索引')
    plt.savefig('causal_attention_msk_mask.png')
    plt.close()
    
    # 保存评估结果
    results = {
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'causal_mask_sparsity': (causal_mask > 0.5).mean(),
        'target_idx': target_idx,
        'model_config': {
            'd_model': 64,
            'dropout': 0.1,
            'share_embedding': True
        }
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
    with open('causal_attention_msk_results.txt', 'w', encoding='utf-8') as f:
        f.write("因果注意力MSK模型评估结果\n")
        f.write("=" * 50 + "\n")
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
    
    logger.info(f"\n详细结果已保存到: causal_attention_msk_results.txt")
    
    return results

if __name__ == "__main__":
    results = test_causal_attention_msk_model()
    print("Causal Attention MSK Model test completed!")