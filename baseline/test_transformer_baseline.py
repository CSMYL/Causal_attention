import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baseline.transformer_baseline_model import TransformerBaselineModel
from baseline.train_baseline_utils import train_baseline_model, evaluate_prediction_accuracy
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
from torch.utils.data import DataLoader, random_split
import logging
import matplotlib.pyplot as plt
import numpy as np
import argparse
import time

print(f"PyTorch版本: {torch.__version__}")

def test_transformer_baseline(prefix="", dataset="creditcard", num_heads=4, num_layers=1, gpu_id=-1):
    """
    测试Transformer baseline模型
    
    Args:
        prefix (str): 结果文件的前缀，用于区分不同的实验
        dataset (str): 数据集选择
        num_heads (int): 多头注意力的头数
        num_layers (int): Transformer层数
        gpu_id (int): GPU编号
    """
    # 设置随机种子，确保结果可复现
    torch.manual_seed(42)
    np.random.seed(42)
    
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
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    logger.info(f"原始数据集大小: {total_size}")
    logger.info(f"训练集大小: {len(train_dataset)} ({len(train_dataset)/total_size*100:.1f}%)")
    logger.info(f"验证集大小: {len(val_dataset)} ({len(val_dataset)/total_size*100:.1f}%)")
    logger.info(f"测试集大小: {len(test_dataset)} ({len(test_dataset)/total_size*100:.1f}%)")
    logger.info(f"训练+验证集大小: {len(train_dataset) + len(val_dataset)} ({(len(train_dataset) + len(val_dataset))/total_size*100:.1f}%)")
    
    # 初始化模型
    logger.info("\n初始化Transformer baseline模型...")
    model = TransformerBaselineModel(
        v=v,  # 特征类型向量
        num_classes_dict=num_classes_dict,
        d_model=64,
        num_heads=num_heads,  # 使用传入的参数
        num_layers=num_layers,  # 使用传入的参数
        dropout=0.1,
        share_embedding=True,
        target_idx=target_idx
    ).to(device)
    
    logger.info(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"多头注意力头数: {num_heads}")
    logger.info(f"Transformer层数: {num_layers}")
    
    # 训练模型
    logger.info("\n开始训练模型...")
    trained_model, history = train_baseline_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        v=v,
        num_classes_dict=num_classes_dict,
        # 预测相关参数
        prediction_idx=target_idx,
        # 训练参数
        learning_rate=1e-3,
        weight_decay=1e-5,
        num_epochs=100,
        patience=10,
        # 优化器参数
        optimizer_name='adam',
        scheduler_name='reduce_on_plateau',
        # 其他参数
        device=device,
        save_dir=None,  # 不保存模型
        log_interval=100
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
    
    # 绘制训练曲线（只显示，不保存）
    plt.figure(figsize=(15, 10))
    
    # 损失曲线
    plt.subplot(2, 3, 1)
    plt.plot(history['train_loss'], label='训练损失')
    plt.plot(history['val_loss'], label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('损失曲线')
    plt.legend()
    
    # 学习率曲线
    plt.subplot(2, 3, 2)
    plt.plot(history['learning_rates'], label='学习率')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('学习率曲线')
    plt.legend()
    
    # 准确率曲线（分类任务）
    if not is_regression:
        plt.subplot(2, 3, 3)
        plt.plot(history['train_accuracy'], label='训练准确率')
        plt.plot(history['val_accuracy'], label='验证准确率')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('准确率曲线')
        plt.legend()
    else:
        plt.subplot(2, 3, 3)
        plt.plot(history['train_mse'], label='训练MSE')
        plt.plot(history['val_mse'], label='验证MSE')
        plt.xlabel('Epoch')
        plt.ylabel('MSE')
        plt.title('MSE曲线')
        plt.legend()
    
    # 其他指标曲线
    plt.subplot(2, 3, 4)
    if is_regression:
        plt.plot(history['train_mse'], label='训练MSE')
        plt.plot(history['val_mse'], label='验证MSE')
        plt.xlabel('Epoch')
        plt.ylabel('MSE')
        plt.title('MSE曲线')
    else:
        plt.plot(history['train_accuracy'], label='训练准确率')
        plt.plot(history['val_accuracy'], label='验证准确率')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('准确率曲线')
    plt.legend()
    
    # 留空两个子图位置
    plt.subplot(2, 3, 5)
    plt.text(0.5, 0.5, 'Baseline Model\nStandard Transformer', ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    plt.text(0.5, 0.5, f'Dataset: {dataset_name}\nHeads: {num_heads}\nLayers: {num_layers}', ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()  # 显示图片，不保存
    plt.close()
    
    # 保存评估结果（只打印，不保存文件）
    results = {
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'target_idx': target_idx,
        'model_config': {
            'd_model': 64,
            'num_heads': num_heads,
            'num_layers': num_layers,
            'dropout': 0.1,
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
    
    # 打印详细结果到控制台
    logger.info(f"\n详细结果:")
    logger.info(f"实验前缀: {prefix if prefix else '无'}")
    logger.info(f"数据集: {dataset_name}")
    logger.info(f"任务类型: {task_type}")
    logger.info(f"数据集划分方式:")
    logger.info(f"  1. 按8:2比例顺序划分训练集和测试集")
    logger.info(f"  2. 从训练集中随机取20%作为验证集")
    logger.info(f"原始数据集大小: {total_size}")
    logger.info(f"训练集大小: {len(train_dataset)} ({len(train_dataset)/total_size*100:.1f}%)")
    logger.info(f"验证集大小: {len(val_dataset)} ({len(val_dataset)/total_size*100:.1f}%)")
    logger.info(f"测试集大小: {len(test_dataset)} ({len(test_dataset)/total_size*100:.1f}%)")
    
    logger.info(f"\n训练集性能:")
    for metric, value in train_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    logger.info(f"\n验证集性能:")
    for metric, value in val_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    logger.info(f"\n测试集性能（最终评估）:")
    for metric, value in test_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    logger.info(f"\n测试完成！")
    
    return results

if __name__ == "__main__":
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='Transformer baseline测试')
    parser.add_argument('--prefix', type=str, default='', 
                       help='结果文件的前缀，用于区分不同的实验（默认：无前缀）')
    parser.add_argument('--dataset', type=str, default='adult',
                       choices=['creditcard', 'synthetic', 'adult', 'cardio', 'diamonds', 'diamonds_mixed', 'housing', 'elevator', 'housesale'],
                       help='选择数据集：creditcard, synthetic, adult, cardio, diamonds, diamonds_mixed, housing, elevator, housesale（默认：adult）')
    parser.add_argument('--num_heads', type=int, default=4, 
                       help='多头注意力的头数（默认：4）')
    parser.add_argument('--num_layers', type=int, default=1, 
                       help='Transformer层数（默认：1）')
    parser.add_argument('--gpu_id', type=int, default=-1, 
                       help='指定GPU编号，-1表示使用默认GPU，-2表示强制使用CPU（默认：-1）')
    
    # 解析命令行参数
    args = parser.parse_args()
    
    print(f"实验前缀: {args.prefix if args.prefix else '无'}")
    print(f"数据集: {args.dataset}")
    print(f"多头注意力头数: {args.num_heads}")
    print(f"Transformer层数: {args.num_layers}")
    print(f"GPU编号: {args.gpu_id}")
    print("-" * 50)
    
    # 运行测试
    results = test_transformer_baseline(prefix=args.prefix, dataset=args.dataset, 
                                      num_heads=args.num_heads, num_layers=args.num_layers,
                                      gpu_id=args.gpu_id)
    print("Transformer Baseline Model test completed!") 