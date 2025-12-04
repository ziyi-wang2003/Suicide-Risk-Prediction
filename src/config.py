"""配置类模块"""


class Config:
    """模型和训练配置"""
    
    # 数据路径
    train_data_path = 'train.csv'
    
    # 模型参数
    model_local_dir = "mental"
    max_seq_length = 512
    max_posts = 5
    hidden_size = 768
    transformer_heads = 8
    transformer_layers = 3
    dropout_rate = 0.3
    
    # 特征融合参数
    use_statistical_features = True
    statistical_features_dim = 64
    
    # 训练参数
    batch_size = 8
    learning_rate_roberta = 2e-5
    learning_rate_transformer = 1e-4
    num_epochs = 20
    warmup_ratio = 0.1
    weight_decay = 0.01
    gradient_accumulation_steps = 2
    max_grad_norm = 1.0
    
    # 学习率调度器选择
    scheduler_type = 'cosine'  # 'linear' or 'cosine'
    
    # K折交叉验证
    n_folds = 5
    
    # 标签
    num_classes = 4
    label_names = ['no_risk', 'ideation', 'behavior', 'attempt']
    
    # 早停
    patience = 5
    min_delta = 0.001
    
    # 标签平滑
    label_smoothing = 0.1
    
    # 混合精度训练
    use_amp = True

