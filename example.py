"""使用示例脚本"""
from datetime import datetime, timedelta
from transformers import AutoTokenizer, RobertaTokenizer

from src.config import Config
from src.utils import set_seed, get_device
from src.predict import load_ensemble_models, ensemble_predict


def predict_example():
    """预测示例"""
    # 设置随机种子
    set_seed(42)
    
    # 获取设备
    device = get_device()
    
    # 配置
    config = Config()
    
    # 初始化分词器
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_local_dir)
    except:
        print("使用 roberta-base 分词器")
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    tokenizer.add_tokens(['[EMPTY]'])
    
    # 加载所有折模型
    print("加载模型...")
    ensemble_models = load_ensemble_models(config, tokenizer, device, config.n_folds)
    
    if not ensemble_models:
        print("错误: 未找到任何模型文件。请先运行 src/main.py 进行训练。")
        return
    
    # 示例数据
    example_posts = [
        "I'm feeling really down lately",
        "Things are getting worse",
        "I don't know what to do anymore",
        "I can't take this pain",
        "Maybe it's time to end it all"
    ]
    
    base_time = datetime.now()
    example_timestamps = [
        base_time - timedelta(days=14),
        base_time - timedelta(days=10),
        base_time - timedelta(days=6),
        base_time - timedelta(days=2),
        base_time
    ]
    
    # 进行集成预测
    print("\n进行预测...")
    result = ensemble_predict(ensemble_models, tokenizer, example_posts, example_timestamps, config, device)
    
    print("\n" + "="*60)
    print("预测结果")
    print("="*60)
    print(f"预测风险等级: {result['predicted_label']} (类别 {result['predicted_class']})")
    print(f"置信度: {result['confidence']:.4f}")
    print(f"\n各类别概率:")
    for i, (label, prob) in enumerate(zip(config.label_names, result['class_probabilities'])):
        print(f"  {label}: {prob:.4f}")


if __name__ == "__main__":
    predict_example()

