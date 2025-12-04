"""模型架构模块"""
import torch
import torch.nn as nn
from transformers import RobertaModel, AutoModel


class CORALLayer(nn.Module):
    """CORAL层，改进的初始化"""
    
    def __init__(self, input_dim, num_classes):
        super(CORALLayer, self).__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(input_dim, num_classes - 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_classes - 1))
        
        # 改进的初始化
        nn.init.xavier_uniform_(self.fc.weight)
        
    def forward(self, x):
        logits = self.fc(x) + self.bias
        return logits


class AttentionPooling(nn.Module):
    """多头注意力池化"""
    
    def __init__(self, hidden_size, num_heads=4):
        super(AttentionPooling, self).__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_size))
        
    def forward(self, hidden_states, attention_mask=None):
        batch_size = hidden_states.size(0)
        query = self.query.expand(batch_size, -1, -1)
        
        if attention_mask is not None:
            attention_mask = ~attention_mask.bool()
        
        attn_output, _ = self.attention(query, hidden_states, hidden_states, key_padding_mask=attention_mask)
        
        return attn_output.squeeze(1)


class HierarchicalSuicideRiskModel(nn.Module):
    """层次化自杀风险预测模型"""
    
    def __init__(self, config):
        super(HierarchicalSuicideRiskModel, self).__init__()
        self.config = config
        
        # 加载模型
        try:
            self.roberta = AutoModel.from_pretrained(
                config.model_local_dir,
                trust_remote_code=False
            )
        except Exception as e:
            print(f"从本地目录加载失败 ({e}), 使用 roberta-base")
            self.roberta = RobertaModel.from_pretrained('roberta-base')
        
        # 冻结RoBERTa的底层以提高效率
        for param in self.roberta.embeddings.parameters():
            param.requires_grad = False
        for layer in self.roberta.encoder.layer[:6]:  # 冻结前6层
            for param in layer.parameters():
                param.requires_grad = False
        
        # 时间间隔嵌入
        self.time_embedding = nn.Sequential(
            nn.Linear(1, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 统计特征处理
        if config.use_statistical_features:
            self.stat_feature_processor = nn.Sequential(
                nn.Linear(config.max_posts * 4, config.statistical_features_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(config.statistical_features_dim, config.statistical_features_dim),
                nn.LayerNorm(config.statistical_features_dim)
            )
        
        # 改进的Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=config.transformer_heads,
            dim_feedforward=config.hidden_size * 4,
            dropout=config.dropout_rate,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.transformer_layers
        )
        
        # 注意力池化
        self.attention_pool = AttentionPooling(config.hidden_size, num_heads=4)
        
        # Dropout层
        self.dropout1 = nn.Dropout(config.dropout_rate)
        self.dropout2 = nn.Dropout(config.dropout_rate * 0.8)
        
        # 最终融合层
        fusion_dim = config.hidden_size
        if config.use_statistical_features:
            fusion_dim += config.statistical_features_dim
            
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate * 0.5)
        )
        
        # CORAL输出层
        self.coral_layer = CORALLayer(config.hidden_size, config.num_classes)
        
        # 额外的分类头用于集成
        self.classification_head = nn.Linear(config.hidden_size, config.num_classes)
        
    def encode_post(self, input_ids, attention_mask):
        """使用RoBERTa编码单个帖子"""
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return outputs.last_hidden_state[:, 0, :]
    
    def forward(self, input_ids, attention_mask, time_intervals, statistical_features=None):
        batch_size, num_posts, seq_len = input_ids.shape
        
        # 编码每个帖子
        post_embeddings = []
        for i in range(num_posts):
            post_repr = self.encode_post(
                input_ids[:, i, :],
                attention_mask[:, i, :]
            )
            post_embeddings.append(post_repr)
        post_embeddings = torch.stack(post_embeddings, dim=1)
        
        # 添加时间嵌入
        if time_intervals is not None:
            expected_len = num_posts - 1
            cur_len = time_intervals.size(1)
            if cur_len < expected_len:
                pad = torch.zeros(time_intervals.size(0), expected_len - cur_len,
                                device=time_intervals.device, dtype=time_intervals.dtype)
                time_intervals_padded = torch.cat([time_intervals, pad], dim=1)
            else:
                time_intervals_padded = time_intervals[:, :expected_len]
            
            time_embeds = self.time_embedding(time_intervals_padded.unsqueeze(-1))
            post_embeddings[:, 1:expected_len+1, :] = post_embeddings[:, 1:expected_len+1, :] + time_embeds
        
        # 应用Transformer编码器
        sequence_output = self.transformer_encoder(post_embeddings)
        
        # 应用注意力池化
        user_representation = self.attention_pool(sequence_output)
        user_representation = self.dropout1(user_representation)
        
        # 与统计特征融合
        if self.config.use_statistical_features and statistical_features is not None:
            stat_features = self.stat_feature_processor(statistical_features)
            user_representation = torch.cat([user_representation, stat_features], dim=-1)
            user_representation = self.fusion_layer(user_representation)
            user_representation = self.dropout2(user_representation)
        
        # 双输出
        coral_logits = self.coral_layer(user_representation)
        class_logits = self.classification_head(user_representation)
        
        return coral_logits, class_logits

