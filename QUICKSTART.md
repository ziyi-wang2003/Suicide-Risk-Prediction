# 快速开始指南

## 1. 环境准备

```bash
# 克隆或下载项目
# 安装依赖
pip install -r requirements.txt
```

## 2. 数据准备

将训练数据 `train.csv` 放在项目根目录下，格式要求：

| 字段 | 类型 | 说明 |
|------|------|------|
| post_sequence | list | 用户发布的帖子序列 |
| created_utc | list | 帖子时间戳序列 |
| suicide_risk | int | 风险等级 (0-3) |

示例：
```csv
post_sequence,created_utc,suicide_risk
"['post1', 'post2', 'post3']","['2023-01-01', '2023-01-05', '2023-01-10']",1
```

## 3. 模型准备（可选）

如果有预训练的 mental health 模型，放在 `mental/` 目录下。否则将自动使用 `roberta-base`。

## 4. 训练模型

### 方法一：使用模块运行
```bash
python -m src.main
```

### 方法二：直接运行
```bash
cd src
python main.py
```

## 5. 查看结果

训练完成后会生成：

- `fold_1_best_model.pt` ~ `fold_5_best_model.pt`: 5个模型文件
- `kfold_results.json`: 交叉验证详细结果
- `confusion_matrix.png`: 混淆矩阵图

## 6. 使用模型预测

```bash
python example.py
```

或者在代码中使用：

```python
from src.config import Config
from src.utils import set_seed, get_device
from src.predict import load_ensemble_models, ensemble_predict
from transformers import AutoTokenizer

# 初始化
set_seed(42)
device = get_device()
config = Config()
tokenizer = AutoTokenizer.from_pretrained('roberta-base')
tokenizer.add_tokens(['[EMPTY]'])

# 加载模型
models = load_ensemble_models(config, tokenizer, device, 5)

# 准备数据
posts = ["post1", "post2", "post3"]
timestamps = [datetime1, datetime2, datetime3]

# 预测
result = ensemble_predict(models, tokenizer, posts, timestamps, config, device)
print(f"风险等级: {result['predicted_label']}")
print(f"置信度: {result['confidence']}")
```

## 7. 调整配置

修改 `src/config.py` 中的参数：

```python
class Config:
    # 根据数据集大小调整
    batch_size = 8          # 内存不足时减小
    num_epochs = 20         # 训练轮数
    max_posts = 5           # 每个用户最多考虑的帖子数
    
    # 根据硬件调整
    use_amp = True          # GPU支持时使用混合精度
```

## 常见问题

### Q: 内存不足怎么办？
A: 减小 `batch_size`，例如改为 4 或 2。

### Q: 训练太慢？
A: 
1. 减少 `num_epochs`
2. 减少 `n_folds`
3. 使用 GPU
4. 启用 `use_amp=True`

### Q: 模型文件在哪？
A: 训练完成后在项目根目录下，命名为 `fold_X_best_model.pt`。

### Q: 如何只训练一次而不是5折？
A: 修改 `src/config.py` 中的 `n_folds = 1`。

## 技术支持

遇到问题请查看：
1. README.md - 详细项目说明
2. 检查数据格式是否正确
3. 确认依赖包版本兼容

