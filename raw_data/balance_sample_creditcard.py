"""
信用卡数据集平衡采样脚本
按label尽可能平衡地取出随机2000条记录
"""

import pandas as pd
import numpy as np
from collections import Counter
import os

def balance_sample_creditcard(input_file='creditcard.csv', output_file='creditcard_balanced_2000.csv', 
                            target_size=2000, random_state=42):
    """
    平衡采样信用卡数据集
    
    Args:
        input_file: 输入文件名
        output_file: 输出文件名
        target_size: 目标样本数量
        random_state: 随机种子
    """
    print(f"正在读取数据集: {input_file}")
    
    # 读取数据（没有列名）
    df = pd.read_csv(input_file, header=None)
    
    print(f"原始数据集大小: {len(df)}")
    print(f"数据集列数: {len(df.columns)}")
    
    # 最后一列是label
    label_column = len(df.columns) - 1
    
    print(f"原始数据集label分布:")
    label_counts = df[label_column].value_counts()
    print(label_counts)
    
    # 按label分组
    fraud_samples = df[df[label_column] == 1]
    normal_samples = df[df[label_column] == 0]
    
    print(f"欺诈样本数量: {len(fraud_samples)}")
    print(f"正常样本数量: {len(normal_samples)}")
    
    # 计算每个类别应该采样的数量
    # 尽可能平衡，但不超过原始数量
    fraud_count = min(len(fraud_samples), target_size // 2)
    normal_count = target_size - fraud_count
    
    print(f"计划采样 - 欺诈样本: {fraud_count}, 正常样本: {normal_count}")
    
    # 随机采样
    np.random.seed(random_state)
    
    if len(fraud_samples) > 0:
        sampled_fraud = fraud_samples.sample(n=fraud_count, random_state=random_state)
    else:
        sampled_fraud = pd.DataFrame()
    
    if len(normal_samples) > 0:
        sampled_normal = normal_samples.sample(n=normal_count, random_state=random_state)
    else:
        sampled_normal = pd.DataFrame()
    
    # 合并采样结果
    balanced_df = pd.concat([sampled_fraud, sampled_normal], ignore_index=True)
    
    # 打乱顺序
    balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    print(f"\n平衡采样后数据集大小: {len(balanced_df)}")
    print(f"平衡采样后label分布:")
    balanced_label_counts = balanced_df[label_column].value_counts()
    print(balanced_label_counts)
    
    # 保存结果（不包含列名）
    output_path = os.path.join(os.path.dirname(input_file), output_file)
    balanced_df.to_csv(output_path, index=False, header=False)
    
    print(f"\n平衡采样数据集已保存到: {output_path}")
    
    # 计算平衡度
    total_samples = len(balanced_df)
    if total_samples > 0:
        balance_ratio = min(balanced_label_counts) / max(balanced_label_counts)
        print(f"数据集平衡度: {balance_ratio:.4f} (1.0表示完全平衡)")
    
    return balanced_df

def main():
    """主函数"""
    print("=" * 50)
    print("信用卡数据集平衡采样工具")
    print("=" * 50)
    
    # 检查输入文件是否存在
    input_file = 'creditcard.csv'
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    # 执行平衡采样
    try:
        balanced_df = balance_sample_creditcard(
            input_file=input_file,
            output_file='creditcard_balanced_2000.csv',
            target_size=2000,
            random_state=42
        )
        
        print("\n" + "=" * 50)
        print("平衡采样完成!")
        print("=" * 50)
        
    except Exception as e:
        print(f"采样过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 