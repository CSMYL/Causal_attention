import torch
import sys
import os
import numpy as np
from torch.utils.data import DataLoader
import logging

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from baseline.transformer_baseline_model import TransformerBaselineModel
from baseline.train_baseline_utils import train_baseline_model, evaluate_prediction_accuracy
from baseline.baseline_datasets import (
    load_creditcard_baseline_dataset,
    load_synthetic_baseline_dataset,
    load_adult_baseline_dataset,
    load_cardio_baseline_dataset,
    load_diamonds_baseline_dataset
)

def test_data_loading():
    """测试数据加载功能"""
    print("=" * 50)
    print("测试数据加载功能")
    print("=" * 50)
    
    datasets = [
        ("creditcard", load_creditcard_baseline_dataset),
        ("synthetic", load_synthetic_baseline_dataset),
        ("adult", load_adult_baseline_dataset),
        ("cardio", load_cardio_baseline_dataset),
        ("diamonds", load_diamonds_baseline_dataset)
    ]
    
    for dataset_name, load_func in datasets:
        try:
            print(f"\n测试 {dataset_name} 数据集:")
            dataset_obj, v, num_classes_dict, target_idx = load_func()
            
            print(f"  ✓ 数据集大小: {len(dataset_obj)}")
            print(f"  ✓ 特征类型向量 v: {v}")
            print(f"  ✓ 目标索引: {target_idx}")
            print(f"  ✓ 分类特征类别数: {num_classes_dict}")
            
            # 测试数据样本
            sample_x, sample_y = dataset_obj[0]
            print(f"  ✓ 输入形状: {sample_x.shape}")
            print(f"  ✓ 目标形状: {sample_y.shape}")
            print(f"  ✓ 输入数据类型: {sample_x.dtype}")
            print(f"  ✓ 目标数据类型: {sample_y.dtype}")
            
            # 测试DataLoader
            dataloader = DataLoader(dataset_obj, batch_size=4, shuffle=False)
            batch_x, batch_y = next(iter(dataloader))
            print(f"  ✓ 批次输入形状: {batch_x.shape}")
            print(f"  ✓ 批次目标形状: {batch_y.shape}")
            
        except Exception as e:
            print(f"  ✗ {dataset_name} 数据集加载失败: {e}")
            return False
    
    print("\n✓ 所有数据集加载测试通过")
    return True

def test_model_initialization():
    """测试模型初始化"""
    print("\n" + "=" * 50)
    print("测试模型初始化")
    print("=" * 50)
    
    try:
        # 使用synthetic数据集进行测试
        dataset_obj, v, num_classes_dict, target_idx = load_synthetic_baseline_dataset()
        
        # 测试不同配置的模型初始化
        configs = [
            {"num_heads": 2, "num_layers": 1},
            {"num_heads": 4, "num_layers": 2},
            {"num_heads": 8, "num_layers": 1}
        ]
        
        for i, config in enumerate(configs):
            print(f"\n测试配置 {i+1}: {config}")
            
            model = TransformerBaselineModel(
                v=v,
                num_classes_dict=num_classes_dict,
                d_model=64,
                num_heads=config["num_heads"],
                num_layers=config["num_layers"],
                dropout=0.1,
                share_embedding=True,
                target_idx=target_idx
            )
            
            print(f"  ✓ 模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
            print(f"  ✓ 模型结构: {type(model).__name__}")
            
            # 测试模型前向传播
            sample_x, sample_y = dataset_obj[0]
            sample_x = sample_x.unsqueeze(0)  # 添加batch维度
            
            with torch.no_grad():
                output = model(sample_x, target_idx=target_idx)
                print(f"  ✓ 前向传播输出形状: {output.shape}")
                print(f"  ✓ 输出数据类型: {output.dtype}")
        
        print("\n✓ 模型初始化测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 模型初始化测试失败: {e}")
        return False

def test_training_pipeline():
    """测试训练流程"""
    print("\n" + "=" * 50)
    print("测试训练流程")
    print("=" * 50)
    
    try:
        # 使用synthetic数据集进行快速训练测试
        dataset_obj, v, num_classes_dict, target_idx = load_synthetic_baseline_dataset()
        
        # 创建小规模数据集用于快速测试
        train_size = min(100, len(dataset_obj))
        test_size = min(20, len(dataset_obj) - train_size)
        
        train_dataset = torch.utils.data.Subset(dataset_obj, range(train_size))
        test_dataset = torch.utils.data.Subset(dataset_obj, range(train_size, train_size + test_size))
        
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
        
        print(f"训练集大小: {len(train_dataset)}")
        print(f"测试集大小: {len(test_dataset)}")
        
        # 初始化模型
        model = TransformerBaselineModel(
            v=v,
            num_classes_dict=num_classes_dict,
            d_model=32,  # 使用较小的维度进行快速测试
            num_heads=2,
            num_layers=1,
            dropout=0.1,
            share_embedding=True,
            target_idx=target_idx
        )
        
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        
        # 进行少量epoch的训练测试
        trained_model, history = train_baseline_model(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,  # 用测试集作为验证集进行快速测试
            v=v,
            num_classes_dict=num_classes_dict,
            prediction_idx=target_idx,
            learning_rate=1e-3,
            weight_decay=1e-5,
            num_epochs=3,  # 只训练3个epoch进行测试
            patience=2,
            optimizer_name='adam',
            scheduler_name='reduce_on_plateau',
            device='cpu',  # 使用CPU进行快速测试
            save_dir=None,  # 不保存模型
            log_interval=1
        )
        
        print(f"✓ 训练完成，训练历史: {list(history.keys())}")
        print(f"✓ 训练损失: {history['train_loss'][-1]:.6f}")
        print(f"✓ 验证损失: {history['val_loss'][-1]:.6f}")
        
        # 测试评估函数
        metrics = evaluate_prediction_accuracy(trained_model, test_loader, target_idx, 'cpu', v)
        print(f"✓ 评估指标: {metrics}")
        
        print("\n✓ 训练流程测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 训练流程测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_end_to_end():
    """端到端测试"""
    print("\n" + "=" * 50)
    print("端到端测试")
    print("=" * 50)
    
    try:
        # 使用diamonds数据集进行端到端测试
        dataset_obj, v, num_classes_dict, target_idx = load_diamonds_baseline_dataset()
        
        print(f"数据集: Diamonds")
        print(f"数据集大小: {len(dataset_obj)}")
        print(f"特征类型: {v}")
        print(f"目标索引: {target_idx}")
        
        # 数据划分
        total_size = len(dataset_obj)
        train_size = min(200, int(0.8 * total_size))
        val_size = min(50, int(0.1 * total_size))
        test_size = min(50, total_size - train_size - val_size)
        
        train_dataset = torch.utils.data.Subset(dataset_obj, range(train_size))
        val_dataset = torch.utils.data.Subset(dataset_obj, range(train_size, train_size + val_size))
        test_dataset = torch.utils.data.Subset(dataset_obj, range(train_size + val_size, train_size + val_size + test_size))
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        print(f"训练集: {len(train_dataset)}")
        print(f"验证集: {len(val_dataset)}")
        print(f"测试集: {len(test_dataset)}")
        
        # 模型初始化
        model = TransformerBaselineModel(
            v=v,
            num_classes_dict=num_classes_dict,
            d_model=32,
            num_heads=2,
            num_layers=1,
            dropout=0.1,
            share_embedding=True,
            target_idx=target_idx
        )
        
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        
        # 训练
        trained_model, history = train_baseline_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            v=v,
            num_classes_dict=num_classes_dict,
            prediction_idx=target_idx,
            learning_rate=1e-3,
            weight_decay=1e-5,
            num_epochs=5,
            patience=3,
            optimizer_name='adam',
            scheduler_name='reduce_on_plateau',
            device='cpu',
            save_dir=None,
            log_interval=1
        )
        
        # 评估
        train_metrics = evaluate_prediction_accuracy(trained_model, train_loader, target_idx, 'cpu', v)
        val_metrics = evaluate_prediction_accuracy(trained_model, val_loader, target_idx, 'cpu', v)
        test_metrics = evaluate_prediction_accuracy(trained_model, test_loader, target_idx, 'cpu', v)
        
        print(f"\n训练集性能: {train_metrics}")
        print(f"验证集性能: {val_metrics}")
        print(f"测试集性能: {test_metrics}")
        
        # 检查性能是否合理
        is_regression = v is not None and target_idx < len(v) and v[target_idx] == 0
        
        if is_regression:
            # 回归任务检查
            if test_metrics['mse'] > 0 and test_metrics['r2'] < 1.0:
                print("✓ 回归性能合理")
            else:
                print("⚠ 回归性能可能异常")
        else:
            # 分类任务检查
            if 0 <= test_metrics['accuracy'] <= 1.0 and 0 <= test_metrics['auc'] <= 1.0:
                print("✓ 分类性能合理")
            else:
                print("⚠ 分类性能可能异常")
        
        print("\n✓ 端到端测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 端到端测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("Baseline Pipeline 联通性和正确性测试")
    print("=" * 60)
    
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 运行各项测试
    tests = [
        ("数据加载测试", test_data_loading),
        ("模型初始化测试", test_model_initialization),
        ("训练流程测试", test_training_pipeline),
        ("端到端测试", test_end_to_end)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} 出现异常: {e}")
            results.append((test_name, False))
    
    # 输出测试结果总结
    print("\n" + "=" * 60)
    print("测试结果总结")
    print("=" * 60)
    
    all_passed = True
    for test_name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有测试通过！Baseline pipeline 工作正常")
    else:
        print("❌ 部分测试失败，请检查相关模块")
    print("=" * 60)

if __name__ == "__main__":
    main() 