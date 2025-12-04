"""预测和推理函数模块"""
import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import DataLoader

from src.dataset import SuicideRiskDataset
from src.model import HierarchicalSuicideRiskModel
from src.loss import coral_predict


def ensemble_predict(models, tokenizer, post_sequence, timestamps, config, device):
    """使用多个模型进行集成预测"""
    all_predictions = []
    all_coral_logits = []
    all_class_logits = []
    
    # 创建临时数据集
    temp_data = pd.DataFrame([{
        'post_sequence': post_sequence,
        'created_utc': timestamps,
        'suicide_risk': 0  # 虚拟标签
    }])
    
    dataset = SuicideRiskDataset(temp_data, tokenizer, config, augment=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    for model in models:
        model.eval()
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                time_intervals = batch['time_intervals'].to(device)
                statistical_features = batch.get('statistical_features', None)
                if statistical_features is not None:
                    statistical_features = statistical_features.to(device)
                
                coral_logits, class_logits = model(
                    input_ids, attention_mask, time_intervals, statistical_features
                )
                
                coral_pred = coral_predict(coral_logits)
                class_pred = torch.argmax(class_logits, dim=1)
                
                all_coral_logits.append(coral_logits.cpu())
                all_class_logits.append(class_logits.cpu())
                all_predictions.append((coral_pred.cpu() + class_pred.cpu()) / 2)
    
    # 平均预测
    avg_prediction = torch.stack(all_predictions).mean(dim=0)
    final_prediction = torch.round(avg_prediction).long()
    
    # 获取置信度分数
    avg_coral_logits = torch.stack(all_coral_logits).mean(dim=0)
    avg_class_logits = torch.stack(all_class_logits).mean(dim=0)
    
    coral_probs = torch.sigmoid(avg_coral_logits)
    class_probs = F.softmax(avg_class_logits, dim=-1)
    
    return {
        'predicted_class': int(final_prediction[0]),
        'predicted_label': config.label_names[int(final_prediction[0])],
        'coral_probabilities': coral_probs[0].numpy(),
        'class_probabilities': class_probs[0].numpy(),
        'confidence': float(class_probs[0].max())
    }


def load_ensemble_models(config, tokenizer, device, n_folds=5):
    """加载所有折的最佳模型"""
    models = []
    for fold in range(n_folds):
        model_path = f'fold_{fold+1}_best_model.pt'
        if os.path.exists(model_path):
            model = HierarchicalSuicideRiskModel(config).to(device)
            model.roberta.resize_token_embeddings(len(tokenizer))
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            models.append(model)
            print(f"已加载第 {fold+1} 折模型")
        else:
            print(f"警告: 未找到第 {fold+1} 折模型")
    return models

