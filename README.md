# Suicide Risk Prediction on Social Media

IEEE BigData 2025 Cup 参赛项目 - 基于社交媒体的自杀风险预测

## 项目简介

本项目使用深度学习方法对社交媒体用户的自杀风险进行分类预测。模型采用层次化架构，结合 RoBERTa 预训练模型和 Transformer 编码器，支持多帖子序列分析和时间间隔建模。

## 风险等级

- **no_risk** (0): 无风险
- **ideation** (1): 自杀想法
- **behavior** (2): 自杀行为
- **attempt** (3): 自杀企图

## 项目结构

```
.
├── src/
│   ├── __init__.py            # 包初始化
│   ├── config.py              # 配置参数
│   ├── utils.py               # 工具函数
│   ├── data_augmentation.py   # 数据增强
│   ├── dataset.py             # 数据集类
│   ├── loss.py                # 损失函数
│   ├── model.py               # 模型架构
│   ├── train.py               # 训练函数
│   ├── predict.py             # 预测函数
│   └── main.py                # 主程序入口
├── example.py                 # 使用示例
├── train.csv                  # 训练数据（需自行准备）
├── requirements.txt           # 依赖包
├── .gitignore                 # Git忽略文件
├── LICENSE                    # 许可证
└── README.md                  # 项目说明
```

## 主要特性

- **层次化模型**: 帖子级编码 + 用户级聚合
- **时间建模**: 考虑帖子之间的时间间隔
- **统计特征**: 文本长度、单词数、标点符号等
- **数据增强**: 随机删除、随机交换等文本增强方法
- **组合损失**: CORAL + 交叉熵 + Focal Loss
- **K折交叉验证**: 5折交叉验证提高模型鲁棒性
- **集成预测**: 多模型集成提升预测准确率

## 环境要求

- Python 3.8+
- CUDA (推荐使用GPU训练)

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据准备

训练数据 `train.csv` 应包含以下字段：

- `post_sequence`: 用户帖子序列（列表格式）
- `created_utc`: 帖子时间戳（列表格式）
- `suicide_risk`: 自杀风险等级 (0-3)

## 模型文件

模型文件需要放在 `mental/` 目录下，或者代码会自动使用 `roberta-base`。

## 使用方法

### 训练模型

```bash
python -m src.main
```

或者：

```bash
cd src
python main.py
```

训练过程会：
1. 进行5折交叉验证
2. 保存每折的最佳模型（`fold_X_best_model.pt`）
3. 生成交叉验证结果（`kfold_results.json`）
4. 绘制混淆矩阵（`confusion_matrix.png`）

### 使用已训练模型进行预测

训练完成后，可以使用示例脚本进行预测：

```bash
python example.py
```

### 修改配置

在 `src/config.py` 中修改模型和训练参数：

```python
class Config:
    # 数据路径
    train_data_path = 'train.csv'
    
    # 模型参数
    max_seq_length = 512
    max_posts = 5
    
    # 训练参数
    batch_size = 8
    num_epochs = 20
    # ...
```

## 模型架构

1. **RoBERTa编码器**: 对每个帖子进行语义编码
2. **时间嵌入层**: 编码帖子时间间隔信息
3. **Transformer编码器**: 建模帖子序列关系
4. **注意力池化**: 聚合序列表示
5. **特征融合**: 结合统计特征
6. **双输出头**: CORAL层 + 分类头

## 评估指标

- **Macro F1 Score**: 宏平均F1分数
- **MAE**: 平均绝对误差
- **Quadratic Kappa**: 二次加权Kappa系数

## 输出文件

- `fold_X_best_model.pt`: 每折最佳模型权重
- `kfold_results.json`: 交叉验证详细结果
- `confusion_matrix.png`: 混淆矩阵可视化

## 注意事项

- 建议使用GPU训练（支持混合精度训练）
- 训练时间较长，建议使用早停机制
- 可根据数据集大小调整 `batch_size` 和 `max_posts`

## 快速开始

详细的快速开始指南请查看 [QUICKSTART.md](QUICKSTART.md)

## 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

本项目主要用于学术研究和竞赛目的。

