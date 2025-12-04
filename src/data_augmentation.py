"""文本数据增强模块"""
import random


class TextAugmentation:
    """文本数据增强"""
    
    @staticmethod
    def random_deletion(text, p=0.1):
        """随机删除单词"""
        if len(text.split()) == 1:
            return text
        words = text.split()
        new_words = []
        for word in words:
            if random.random() > p:
                new_words.append(word)
        if len(new_words) == 0:
            return words[random.randint(0, len(words)-1)]
        return ' '.join(new_words)
    
    @staticmethod
    def random_swap(text, n=1):
        """随机交换单词位置"""
        words = text.split()
        for _ in range(n):
            if len(words) >= 2:
                idx1, idx2 = random.sample(range(len(words)), 2)
                words[idx1], words[idx2] = words[idx2], words[idx1]
        return ' '.join(words)

