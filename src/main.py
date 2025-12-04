"""主执行文件"""
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime, timedelta
from transformers import AutoTokenizer, RobertaTokenizer

from src.config import Config
from src.utils import set_seed, get_device
from src.train import train_kfold
from src.predict import load_ensemble_models, ensemble_predict


def main():
    """主函数"""
    # 设置随机种子
    set_seed(42)
    
    # 获取设备
    device = get_device()
    
    # 配置
    config = Config()
    
    # 使用K折交叉验证训练
    print("\n" + "="*60)
    print("开始K折交叉验证训练")
    print("="*60)
    fold_results, overall_f1, overall_mae, overall_kappa = train_kfold(config, device)
    
    # 加载集成模型进行推理
    print("\n" + "="*60)
    print("集成推理示例")
    print("="*60)
    
    # 初始化分词器用于推理
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_local_dir)
    except:
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    tokenizer.add_tokens(['[EMPTY]'])
    
    # 加载所有折模型
    ensemble_models = load_ensemble_models(config, tokenizer, device, config.n_folds)
    
    if ensemble_models:
        # 示例推理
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
        result = ensemble_predict(ensemble_models, tokenizer, example_posts, example_timestamps, config, device)
        
        print(f"\n预测风险等级: {result['predicted_label']} (类别 {result['predicted_class']})")
        print(f"置信度: {result['confidence']:.4f}")
        print(f"类别概率: {result['class_probabilities']}")
        print(f"CORAL概率: {result['coral_probabilities']}")
    
    print("\n" + "="*60)
    print("训练完成!")
    print("="*60)


if __name__ == "__main__":
    main()

