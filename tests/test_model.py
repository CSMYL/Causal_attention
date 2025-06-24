import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.casual_attention_model_test import MaskedReconstructTransformer
from datasets.synthetic_dataset import load_synthetic_reconstruct_dataset
from torch.utils.data import DataLoader, random_split
from utils.train_utils import train_model
import logging
import matplotlib.pyplot as plt
import torch.nn.functional as F
import numpy as np
from models.mask_generators import MaskGenerator, GumbelSoftmaxMaskGenerator, SigmoidMaskGenerator

print(f"PyTorch版本: {torch.__version__}")

def test_model_training():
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
    logger.info("加载数据集...")
    dataset, v, num_classes_dict = load_synthetic_reconstruct_dataset()
    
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
    
    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # 获取一个批次的数据查看维度
    for batch_x, batch_y in train_loader:
        logger.info(f"批次输入形状: {batch_x.shape}")
        logger.info(f"批次目标形状: {batch_y.shape}")
        break
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"验证集大小: {len(val_dataset)}")
    
    # 初始化mask生成器
    logger.info("\n初始化mask生成器...")
    mask_generator = SigmoidMaskGenerator(
        num_features=len(v),
        initial_threshold=0.2,
        final_threshold=0.2,
        threshold_multiplier=1.1
    )
    
    # 初始化模型
    logger.info("\n初始化模型...")
    model = MaskedReconstructTransformer(
        v=v,  # 特征类型向量
        num_classes_dict=num_classes_dict,  # 分类特征类别数
        d_model=64,  # 隐藏层维度
        dropout=0.1,  # dropout率
        share_embedding=True,  # 是否共享编码器和解码器的参数
        mask_generator=mask_generator  # 使用SigmoidMaskGenerator
    ).to(device)  # 将模型移到正确的设备上
    
    # 训练模型
    logger.info("\n开始训练模型...")
    trained_model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        v=v,
        num_classes_dict=num_classes_dict,
        # 训练参数
        learning_rate=1e-3,
        weight_decay=1e-5,
        num_epochs=50,  # 减少epoch数用于测试
        patience=10,
        # DAG相关参数
        lambda_sparse=5e-5,
        rho=0.5,  # 降低DAG约束的权重
        alpha=1,  # 降低额外的DAG约束权重
        # 优化器参数
        optimizer_name='adam',
        scheduler_name='reduce_on_plateau',
        # 其他参数
        device=device,  # 使用之前设置的设备
        save_dir='checkpoints',  # 保存模型到checkpoints目录
        log_interval=5
    )
    
    # 打印训练历史
    logger.info("\n训练历史:")
    logger.info(f"最终训练损失: {history['train_loss'][-1]:.4f}")
    logger.info(f"最终验证损失: {history['val_loss'][-1]:.4f}")
    
    # 绘制训练曲线
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='训练损失')
    plt.plot(history['val_loss'], label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练和验证损失曲线')
    plt.legend()
    plt.savefig('training_curves.png')
    plt.close()
    
    # 测试模型推理
    logger.info("\n测试模型推理...")
    trained_model.eval()
    with torch.no_grad():
        # 获取一个验证批次
        test_batch_x, test_batch_y = next(iter(val_loader))
        
        # 将数据移到正确的设备上
        test_batch_x = test_batch_x.to(device)
        test_batch_y = test_batch_y.to(device)
        
        # 前向传播
        outputs, _ = trained_model(test_batch_x)
        
        # 获取最终的因果mask
        causal_mask = trained_model.get_causal_mask()
        
        logger.info(f"\n掩码矩阵稀疏度: {(causal_mask > 0.5).mean():.2f}")
        logger.info(f"掩码矩阵示例:\n{causal_mask[:5, :5]}")
        
        # 保存掩码矩阵可视化
        plt.figure(figsize=(8, 8))
        plt.imshow(causal_mask, cmap='viridis')
        plt.colorbar()
        plt.title('因果掩码矩阵')
        plt.savefig('causal_mask.png')
        plt.close()

if __name__ == "__main__":
    test_model_training()
    print("All tests passed!") 