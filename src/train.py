"""训练和评估函数模块"""
import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, 
    RobertaTokenizer,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix, cohen_kappa_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import ast

from src.dataset import SuicideRiskDataset
from src.model import HierarchicalSuicideRiskModel
from src.loss import CombinedLoss, coral_predict


def train_epoch(model, dataloader, optimizer, scheduler, loss_fn, config, device, scaler=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    loss_components = defaultdict(float)
    
    progress_bar = tqdm(dataloader, desc='Training')
    
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        time_intervals = batch['time_intervals'].to(device)
        labels = batch['label'].to(device)
        statistical_features = batch.get('statistical_features', None)
        if statistical_features is not None:
            statistical_features = statistical_features.to(device)
        
        # 混合精度训练
        if config.use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                coral_logits, class_logits = model(input_ids, attention_mask, time_intervals, statistical_features)
                loss, components = loss_fn(coral_logits, class_logits, labels)
        else:
            coral_logits, class_logits = model(input_ids, attention_mask, time_intervals, statistical_features)
            loss, components = loss_fn(coral_logits, class_logits, labels)
        
        loss = loss / config.gradient_accumulation_steps
        
        # 反向传播
        if config.use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
            if config.use_amp and scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad()
        
        # 跟踪指标
        total_loss += loss.item() * config.gradient_accumulation_steps
        for k, v in components.items():
            loss_components[k] += v.item()
        
        # 使用集成预测
        coral_preds = coral_predict(coral_logits)
        class_preds = torch.argmax(class_logits, dim=1)
        # 平均预测
        preds = (coral_preds + class_preds) / 2
        preds = torch.round(preds).long()
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': loss.item() * config.gradient_accumulation_steps})
    
    avg_loss = total_loss / len(dataloader)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, macro_f1, loss_components


def evaluate(model, dataloader, loss_fn, config, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_coral_preds = []
    all_class_preds = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            time_intervals = batch['time_intervals'].to(device)
            labels = batch['label'].to(device)
            statistical_features = batch.get('statistical_features', None)
            if statistical_features is not None:
                statistical_features = statistical_features.to(device)
            
            coral_logits, class_logits = model(input_ids, attention_mask, time_intervals, statistical_features)
            loss, _ = loss_fn(coral_logits, class_logits, labels)
            
            total_loss += loss.item()
            
            # 集成预测
            coral_preds = coral_predict(coral_logits)
            class_preds = torch.argmax(class_logits, dim=1)
            preds = (coral_preds + class_preds) / 2
            preds = torch.round(preds).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_coral_preds.extend(coral_preds.cpu().numpy())
            all_class_preds.extend(class_preds.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    mae = np.mean(np.abs(np.array(all_preds) - np.array(all_labels)))
    kappa = cohen_kappa_score(all_labels, all_preds, weights='quadratic')
    
    # 每个类别的F1分数
    class_f1_scores = f1_score(all_labels, all_preds, average=None)
    
    print("\n分类报告 (集成):")
    print(classification_report(all_labels, all_preds, 
                              target_names=config.label_names,
                              digits=4))
    
    return avg_loss, macro_f1, mae, kappa, all_preds, all_labels, class_f1_scores


def load_data(config):
    """加载数据"""
    print("加载数据...")
    if str(config.train_data_path).lower().endswith('.csv'):
        data = pd.read_csv(config.train_data_path, dtype=str)
        
        def _parse_list_cell(x):
            if pd.isna(x):
                return []
            if isinstance(x, list):
                return x
            if isinstance(x, str):
                try:
                    val = ast.literal_eval(x)
                    if isinstance(val, list):
                        return val
                except Exception:
                    pass
                for sep in ['|||', '||', '\n', ';', '\t']:
                    if sep in x:
                        parts = [s.strip() for s in x.split(sep) if s.strip()]
                        return parts
                return [x]
            return [x]

        data['post_sequence'] = data.get('post_sequence', '').apply(_parse_list_cell)
        
        def _parse_times(x):
            if pd.isna(x):
                return []
            if isinstance(x, list):
                return [pd.to_datetime(t, errors='coerce') for t in x]
            if isinstance(x, str):
                try:
                    val = ast.literal_eval(x)
                    if isinstance(val, list):
                        return [pd.to_datetime(t, errors='coerce') for t in val]
                except Exception:
                    pass
                for sep in ['|||', '||', '\n', ';', '\t']:
                    if sep in x:
                        parts = [s.strip() for s in x.split(sep) if s.strip()]
                        return [pd.to_datetime(t, errors='coerce') for t in parts]
                return [pd.to_datetime(x, errors='coerce')]
            return [pd.to_datetime(x, errors='coerce')]

        data['created_utc'] = data.get('created_utc', '').apply(_parse_times)
        
        if 'suicide_risk' in data.columns:
            data['suicide_risk'] = data['suicide_risk'].astype(int)
    else:
        import pickle
        with open(config.train_data_path, 'rb') as f:
            data = pickle.load(f)
    
    print(f"总样本数: {len(data)}")
    print(f"标签分布: \n{data['suicide_risk'].value_counts().sort_index()}")
    
    return data


def train_kfold(config, device):
    """K折交叉验证训练"""
    # 加载数据
    data = load_data(config)
    
    # 初始化分词器
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_local_dir)
    except:
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    
    tokenizer.add_tokens(['[EMPTY]'])
    
    # K折设置
    kfold = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=42)
    
    # 结果存储
    fold_results = []
    all_oof_predictions = np.zeros(len(data))
    all_oof_labels = data['suicide_risk'].values
    
    # 计算类别权重
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(data['suicide_risk']),
        y=data['suicide_risk']
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    
    # 训练每一折
    for fold, (train_idx, val_idx) in enumerate(kfold.split(data, data['suicide_risk'])):
        print(f"\n{'='*60}")
        print(f"第 {fold + 1}/{config.n_folds} 折")
        print(f"{'='*60}")
        
        # 分割数据
        train_data = data.iloc[train_idx].reset_index(drop=True)
        val_data = data.iloc[val_idx].reset_index(drop=True)
        
        print(f"训练样本: {len(train_data)}")
        print(f"验证样本: {len(val_data)}")
        
        # 创建数据集
        train_dataset = SuicideRiskDataset(train_data, tokenizer, config, augment=True)
        val_dataset = SuicideRiskDataset(val_data, tokenizer, config, augment=False)
        
        # 创建数据加载器（训练集使用加权采样）
        labels = train_data['suicide_risk'].values
        class_counts = np.bincount(labels.astype(int))
        weights = 1.0 / (class_counts + 1e-8)
        sample_weights = weights[labels.astype(int)]
        sampler = WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # 初始化模型
        model = HierarchicalSuicideRiskModel(config).to(device)
        model.roberta.resize_token_embeddings(len(tokenizer))
        
        # 初始化损失函数
        loss_fn = CombinedLoss(config.num_classes, class_weights, config.label_smoothing)
        
        # 设置优化器
        roberta_params = list(model.roberta.parameters())
        other_params = [p for n, p in model.named_parameters() if 'roberta' not in n]
        
        optimizer = AdamW([
            {'params': roberta_params, 'lr': config.learning_rate_roberta},
            {'params': other_params, 'lr': config.learning_rate_transformer}
        ], weight_decay=config.weight_decay)
        
        # 设置调度器
        total_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
        warmup_steps = int(total_steps * config.warmup_ratio)
        
        if config.scheduler_type == 'cosine':
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        else:
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        
        # 混合精度缩放器
        scaler = torch.cuda.amp.GradScaler() if config.use_amp and torch.cuda.is_available() else None
        
        # 训练循环
        best_val_f1 = 0
        best_val_kappa = 0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(config.num_epochs):
            print(f"\nEpoch {epoch+1}/{config.num_epochs}")
            
            # 训练
            train_loss, train_f1, train_components = train_epoch(
                model, train_loader, optimizer, scheduler, loss_fn, config, device, scaler
            )
            print(f"训练损失: {train_loss:.4f}, 训练F1: {train_f1:.4f}")
            print(f"损失组件 - CORAL: {train_components['coral']/len(train_loader):.4f}, "
                  f"CE: {train_components['ce']/len(train_loader):.4f}, "
                  f"Focal: {train_components['focal']/len(train_loader):.4f}")
            
            # 验证
            val_loss, val_f1, val_mae, val_kappa, val_preds, val_labels, class_f1 = evaluate(
                model, val_loader, loss_fn, config, device
            )
            print(f"验证损失: {val_loss:.4f}, 验证F1: {val_f1:.4f}, "
                  f"验证MAE: {val_mae:.4f}, 验证Kappa: {val_kappa:.4f}")
            print(f"每类F1: {dict(zip(config.label_names, class_f1))}")
            
            # 检查改进
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_kappa = val_kappa
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"✓ 新的最佳模型! F1: {best_val_f1:.4f}, Kappa: {best_val_kappa:.4f}")
                
                # 保存折模型
                torch.save({
                    'fold': fold,
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_f1': best_val_f1,
                    'val_kappa': best_val_kappa,
                    'config': config
                }, f'fold_{fold+1}_best_model.pt')
            else:
                patience_counter += 1
                if patience_counter >= config.patience:
                    print("早停触发!")
                    break
        
        # 加载最佳模型进行折预测
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            
        # 获取该折的最终验证预测
        _, val_f1, val_mae, val_kappa, val_preds, _, class_f1 = evaluate(
            model, val_loader, loss_fn, config, device
        )
        
        # 存储OOF预测
        all_oof_predictions[val_idx] = val_preds
        
        # 存储折结果
        fold_results.append({
            'fold': fold + 1,
            'val_f1': val_f1,
            'val_mae': val_mae,
            'val_kappa': val_kappa,
            'per_class_f1': class_f1
        })
        
        print(f"\n第 {fold+1} 折最终结果:")
        print(f"Macro F1: {val_f1:.4f}")
        print(f"MAE: {val_mae:.4f}")
        print(f"二次加权Kappa: {val_kappa:.4f}")
    
    # 总体结果
    print("\n" + "="*60)
    print("交叉验证结果")
    print("="*60)
    
    # 计算总体指标
    overall_f1 = f1_score(all_oof_labels, all_oof_predictions, average='macro')
    overall_mae = np.mean(np.abs(all_oof_predictions - all_oof_labels))
    overall_kappa = cohen_kappa_score(all_oof_labels, all_oof_predictions, weights='quadratic')
    
    print(f"\n总体OOF Macro F1: {overall_f1:.4f}")
    print(f"总体OOF MAE: {overall_mae:.4f}")
    print(f"总体OOF Kappa: {overall_kappa:.4f}")
    
    # 每折摘要
    print("\n每折结果:")
    for result in fold_results:
        print(f"第 {result['fold']} 折: F1={result['val_f1']:.4f}, "
              f"MAE={result['val_mae']:.4f}, Kappa={result['val_kappa']:.4f}")
    
    # 平均值和标准差
    avg_f1 = np.mean([r['val_f1'] for r in fold_results])
    std_f1 = np.std([r['val_f1'] for r in fold_results])
    avg_mae = np.mean([r['val_mae'] for r in fold_results])
    std_mae = np.std([r['val_mae'] for r in fold_results])
    avg_kappa = np.mean([r['val_kappa'] for r in fold_results])
    std_kappa = np.std([r['val_kappa'] for r in fold_results])
    
    print(f"\n平均F1: {avg_f1:.4f} ± {std_f1:.4f}")
    print(f"平均MAE: {avg_mae:.4f} ± {std_mae:.4f}")
    print(f"平均Kappa: {avg_kappa:.4f} ± {std_kappa:.4f}")
    
    # 混淆矩阵
    print("\n总体混淆矩阵:")
    cm = confusion_matrix(all_oof_labels, all_oof_predictions)
    print(cm)
    
    # 保存结果
    results = {
        'fold_results': fold_results,
        'overall_f1': overall_f1,
        'overall_mae': overall_mae,
        'overall_kappa': overall_kappa,
        'oof_predictions': all_oof_predictions.tolist(),
        'true_labels': all_oof_labels.tolist(),
        'confusion_matrix': cm.tolist()
    }
    
    with open('kfold_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # 绘制混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.label_names,
                yticklabels=config.label_names)
    plt.title('Overall Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()
    
    return fold_results, overall_f1, overall_mae, overall_kappa

