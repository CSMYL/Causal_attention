def should_update_batch(batch_idx, update_strategy):
    """
    判断当前batch是否应该更新
    
    Args:
        batch_idx: 当前batch索引
        update_strategy: (num, interval, offset) 更新策略
        - num: 更新的batch数量
        - interval: 间隔大小
        - offset: 偏移量，0表示从开始更新，1表示从结束更新
        
    Returns:
        bool: 是否应该更新
    """
    num, interval, offset = update_strategy
    
    if interval <= 0:
        return True  # 总是更新
    
    # 计算当前batch在间隔中的位置（从0开始）
    position_in_interval = (batch_idx % interval)
    
    if offset == 0:
        # 更新前num个batch
        return position_in_interval < num
    else:
        # 更新后num个batch（从interval-num开始）
        return position_in_interval >= (interval - num)

# 测试每5个batch更新最后一个
strategy = (1, 5, 1)
print(f"策略: {strategy} - 每5个batch更新最后一个")
print("batch_idx | position_in_interval | should_update")
print("-" * 50)

for batch_idx in range(20):
    position_in_interval = batch_idx % 5
    should_update = should_update_batch(batch_idx, strategy)
    print(f"{batch_idx:8d} | {position_in_interval:19d} | {should_update}")

print("\n" + "="*50)
print("测试每5个batch更新前4个")
strategy2 = (4, 5, 0)
for batch_idx in range(20):
    position_in_interval = batch_idx % 5
    should_update = should_update_batch(batch_idx, strategy2)
    print(f"batch_idx={batch_idx:2d}, position={position_in_interval}, should_update={should_update}") 