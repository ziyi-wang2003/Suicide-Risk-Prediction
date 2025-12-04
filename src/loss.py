"""损失函数模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict


class FocalLoss(nn.Module):
    """Focal Loss用于不平衡分类"""
    
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
            
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CORALLoss(nn.Module):
    """CORAL损失用于有序回归"""
    
    def __init__(self, num_classes):
        super(CORALLoss, self).__init__()
        self.num_classes = num_classes
        
    def forward(self, logits, labels):
        batch_size = labels.shape[0]
        levels = logits.shape[1]
        
        cumulative_labels = torch.zeros(batch_size, levels).to(labels.device)
        for i in range(levels):
            cumulative_labels[:, i] = (labels > i).float()
        
        loss = F.binary_cross_entropy_with_logits(logits, cumulative_labels, reduction='mean')
        
        return loss


class CombinedLoss(nn.Module):
    """组合损失：CORAL + 交叉熵 + Focal"""
    
    def __init__(self, num_classes, class_weights=None, label_smoothing=0.0):
        super(CombinedLoss, self).__init__()
        self.num_classes = num_classes
        self.coral_weight = 0.5
        self.ce_weight = 0.3
        self.focal_weight = 0.2
        
        # CORAL Loss
        self.coral_loss = CORALLoss(num_classes)
        
        # Cross Entropy with label smoothing
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing
        )
        
        # Focal Loss
        self.focal_loss = FocalLoss(alpha=class_weights, gamma=2)
        
    def forward(self, coral_logits, class_logits, labels):
        # CORAL loss
        coral_l = self.coral_loss(coral_logits, labels)
        
        # Cross entropy loss
        ce_l = self.ce_loss(class_logits, labels)
        
        # Focal loss
        focal_l = self.focal_loss(class_logits, labels)
        
        # Combined loss
        total_loss = (self.coral_weight * coral_l + 
                     self.ce_weight * ce_l + 
                     self.focal_weight * focal_l)
        
        return total_loss, {'coral': coral_l, 'ce': ce_l, 'focal': focal_l}


def coral_predict(logits):
    """将CORAL logits转换为类别预测"""
    probas = torch.sigmoid(logits)
    predict_levels = probas > 0.5
    predicted_labels = torch.sum(predict_levels, dim=1)
    return predicted_labels

