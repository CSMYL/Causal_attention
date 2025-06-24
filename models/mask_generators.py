import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskGenerator(nn.Module):
    """Mask生成器的基类"""
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        
    def forward(self, mask_logits, batch_size):
        """生成训练用的mask
        
        Args:
            mask_logits: 外部传入的mask_logits参数
            batch_size: batch大小
            
        Returns:
            torch.Tensor: shape为[batch_size, num_features, num_features]的mask
        """
        raise NotImplementedError
        
    def get_causal_mask(self, mask_logits):
        """获取最终的因果结构mask
        
        Args:
            mask_logits: 外部传入的mask_logits参数
            
        Returns:
            numpy.ndarray: shape为[num_features, num_features]的因果结构矩阵
        """
        raise NotImplementedError
        
    def update_parameters(self):
        """更新生成器的参数（如温度等）"""
        raise NotImplementedError
        
    def update_parameters_for_early_stopping(self):
        """更新参数（在早停机制中调用）"""
        raise NotImplementedError
        
    def get_parameters(self):
        """获取当前参数状态
        
        Returns:
            dict: 包含当前参数状态的字典
        """
        raise NotImplementedError
        
    def initialize_mask_logits(self, device='cpu'):
        """初始化mask_logits
        
        Args:
            device: 设备
            
        Returns:
            torch.Tensor: 初始化后的mask_logits
        """
        raise NotImplementedError

class GumbelSoftmaxMaskGenerator(MaskGenerator):
    """使用Gumbel-Softmax的Mask生成器"""
    def __init__(self, num_features, initial_temperature=0.5, final_temperature=2.0, temperature_multiplier=1.1):
        super().__init__(num_features)
        
        # 温度参数设置
        self.initial_temperature = initial_temperature
        self.final_temperature = final_temperature
        self.temperature = initial_temperature
        self.temperature_multiplier = temperature_multiplier
        
        # 存储当前的Gumbel噪声
        self.current_gumbel_noise = None
        
    def _prepare_logits(self, mask_logits):
        """准备logits，处理对角线"""
        diag_mask = torch.eye(self.num_features, device=mask_logits.device)
        mask_logits_no_diag = mask_logits.clone()
        mask_logits_no_diag = mask_logits_no_diag * (1 - diag_mask)
        mask_logits_no_diag = mask_logits_no_diag + diag_mask * (-1e9)
        return mask_logits_no_diag, diag_mask
    
    def forward(self, mask_logits, batch_size):
        """生成训练用的mask"""
        mask_logits_no_diag, diag_mask = self._prepare_logits(mask_logits)
        
        if self.training:
            # 训练时使用Gumbel-Softmax
            if self.current_gumbel_noise is None:
                self.current_gumbel_noise = 0.5 * -torch.log(-torch.log(torch.rand_like(mask_logits_no_diag) + 1e-10) + 1e-10)
            noisy_logits = (mask_logits_no_diag + self.current_gumbel_noise) / self.temperature
        else:
            # 评估时直接使用logits
            noisy_logits = mask_logits_no_diag / self.temperature
            
        # 应用softmax
        mask = F.softmax(noisy_logits, dim=-1)
        
        # 强制对角线置0
        mask = mask * (1 - diag_mask)
        
        # 扩展mask到batch维度
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        
        return mask
    
    def update_temperature(self):
        """更新温度参数，从0.5开始，每次乘以一个大于1的数，直到达到最大值"""
        self.temperature = min(self.temperature * self.temperature_multiplier, self.final_temperature)
        return self.temperature
        
    def get_causal_mask(self, mask_logits):
        """生成评估用的mask"""
        mask_logits_no_diag, diag_mask = self._prepare_logits(mask_logits)
        mask = F.softmax(mask_logits_no_diag / self.temperature, dim=-1)
        mask = mask * (1 - diag_mask)
        return mask
        
    def update_parameters(self):
        """更新参数"""
        # 更新温度参数
        self.temperature = min(
            self.temperature * self.temperature_multiplier,
            self.final_temperature
        )
        
        # 更新Gumbel噪声
        self.current_gumbel_noise = None
        
    def get_parameters(self):
        """获取当前参数"""
        return {
            'temperature': self.temperature,
            'initial_temperature': self.initial_temperature,
            'final_temperature': self.final_temperature,
            'temperature_multiplier': self.temperature_multiplier
        }
        
    def initialize_mask_logits(self, device='cpu'):
        """初始化mask_logits
        
        Args:
            device: 设备
            
        Returns:
            torch.Tensor: 初始化后的mask_logits
        """
        random_values = torch.rand(self.num_features, self.num_features, device=device) * 5 + 5
        random_values.fill_diagonal_(-10.0)
        return random_values

class SigmoidMaskGenerator(MaskGenerator):
    """使用Sigmoid函数的Mask生成器，通过阈值控制稀疏性"""
    def __init__(self, num_features, initial_threshold=0.1, final_threshold=0.3, threshold_multiplier=1.1):
        super().__init__(num_features)
        
        # 阈值参数设置
        self.initial_threshold = initial_threshold
        self.final_threshold = final_threshold
        self.threshold = initial_threshold
        self.threshold_multiplier = threshold_multiplier
        
    def _get_diag_mask(self, device):
        """获取对角线为0的mask"""
        return 1 - torch.eye(self.num_features, device=device)
    
    def forward(self, mask_logits, batch_size):
        """生成训练用的mask
        
        Args:
            mask_logits: 外部传入的mask_logits参数
            batch_size: batch大小
            
        Returns:
            torch.Tensor: shape为[batch_size, num_features, num_features]的mask
        """
        # 应用sigmoid函数
        mask = torch.sigmoid(mask_logits)
        # mask = mask_logits
        # 强制对角线为0
        mask = mask * self._get_diag_mask(mask_logits.device)
        
        # 扩展mask到batch维度
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        
        return mask
    
    def get_causal_mask(self, mask_logits):
        """生成评估用的mask
        
        Args:
            mask_logits: 外部传入的mask_logits参数
            
        Returns:
            torch.Tensor: shape为[num_features, num_features]的因果结构矩阵
        """
        mask = torch.sigmoid(mask_logits)
        # mask = mask_logits
        # 评估时使用阈值，低于阈值的设为0，其他的保持原值
        mask = torch.where(mask > self.threshold, mask, torch.zeros_like(mask))
        # 强制对角线为0
        mask = mask * self._get_diag_mask(mask_logits.device)
        return mask
    
    def update_parameters(self):
        """更新参数（每个epoch调用）"""
        pass
    
    def update_parameters_for_early_stopping(self):
        """更新参数（在早停机制中调用）"""
        # 更新阈值参数
        self.threshold = min(
            self.threshold * self.threshold_multiplier,
            self.final_threshold
        )
    
    def get_parameters(self):
        """获取当前参数"""
        return {
            'threshold': self.threshold,
            'initial_threshold': self.initial_threshold,
            'final_threshold': self.final_threshold,
            'threshold_multiplier': self.threshold_multiplier
        }
    
    def initialize_mask_logits(self, device='cpu'):
        """初始化mask_logits
        
        Args:
            device: 设备
            
        Returns:
            torch.Tensor: 初始化后的mask_logits
        """
        # 使用较小的随机值初始化，范围在[-0.1, 0.1]之间
        random_values = torch.rand(self.num_features, self.num_features, device=device) * 0.2 - 0.1
        # 对角线设为负无穷，确保不自环
        random_values.fill_diagonal_(float('0'))
        return random_values 