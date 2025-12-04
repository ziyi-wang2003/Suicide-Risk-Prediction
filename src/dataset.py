"""数据集模块"""
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from src.data_augmentation import TextAugmentation


class SuicideRiskDataset(Dataset):
    """自杀风险数据集，支持数据增强和统计特征"""
    
    def __init__(self, data, tokenizer, config, augment=False):
        self.data = data
        self.tokenizer = tokenizer
        self.config = config
        self.augment = augment
        self.augmentor = TextAugmentation()
        
    def __len__(self):
        return len(self.data)
    
    def _augment_text(self, text):
        """应用文本增强"""
        if self.augment and random.random() < 0.3:  # 30%概率增强
            if random.random() < 0.5:
                text = self.augmentor.random_deletion(text)
            else:
                text = self.augmentor.random_swap(text)
        return text
    
    def _extract_statistical_features(self, posts):
        """提取统计特征"""
        features = []
        
        for post in posts:
            if pd.isna(post) or post == "" or post == "[EMPTY]":
                features.extend([0, 0, 0, 0])
            else:
                # 文本长度
                features.append(len(post))
                # 单词数
                features.append(len(post.split()))
                # 感叹号数量
                features.append(post.count('!'))
                # 问号数量
                features.append(post.count('?'))
        
        # 归一化
        features = np.array(features, dtype=np.float32)
        if features.max() > 0:
            features = features / (features.max() + 1e-8)
        
        return torch.tensor(features, dtype=torch.float32)
    
    def _process_text(self, text, max_length):
        """文本标记化和填充/截断"""
        if pd.isna(text) or text == "":
            text = "[EMPTY]"
        
        # 应用数据增强
        if self.augment:
            text = self._augment_text(text)
            
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }
    
    def _calculate_time_intervals(self, timestamps):
        """计算帖子之间的时间间隔（天）"""
        intervals = []
        for i in range(1, len(timestamps)):
            if pd.notna(timestamps[i]) and pd.notna(timestamps[i-1]):
                delta = (timestamps[i] - timestamps[i-1]).total_seconds() / 86400
                intervals.append(min(delta, 365))
            else:
                intervals.append(0)
        
        while len(intervals) < self.config.max_posts - 1:
            intervals.append(0)
        intervals = intervals[:self.config.max_posts - 1]
        
        return torch.tensor(intervals, dtype=torch.float32)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        posts = row['post_sequence'] if isinstance(row['post_sequence'], list) else []
        timestamps = row['created_utc'] if isinstance(row['created_utc'], list) else []
        
        while len(posts) < self.config.max_posts:
            posts.append("")
        posts = posts[:self.config.max_posts]
        
        post_encodings = []
        for post in posts:
            post_encodings.append(self._process_text(post, self.config.max_seq_length))
        
        input_ids = torch.stack([enc['input_ids'] for enc in post_encodings])
        attention_mask = torch.stack([enc['attention_mask'] for enc in post_encodings])
        
        time_intervals = self._calculate_time_intervals(timestamps)
        
        # 提取统计特征
        statistical_features = self._extract_statistical_features(posts) if self.config.use_statistical_features else None
        
        label = torch.tensor(row['suicide_risk'], dtype=torch.long)
        
        result = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'time_intervals': time_intervals,
            'label': label
        }
        
        if statistical_features is not None:
            result['statistical_features'] = statistical_features
            
        return result

