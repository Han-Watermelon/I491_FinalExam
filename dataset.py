import pandas as pd
from PIL import Image
import os
from datasets import Dataset
import ast

from transformers import DataCollatorForLanguageModeling
from qwen_vl_utils import process_vision_info
# from transformers import Qwen3VLProcessor # 假设 processor 已经加载
import csv
import re

class Qwen3VLDataCollator:
    def __init__(self, processor):
        self.processor = processor
        self.ignore_index = -100
        # <|im_start|> 
        self.im_start_token_id = 151644 
        # assistant 
        self.assistant_token_id = 77091 
        # \n (换行)
        self.newline_token_id = 198

    def __call__(self, examples):
        # 1. 提取所有样本的消息列表
        texts = [example['text'] for example in examples] 
        # 2. 提取所有样本的图像 
        # image_inputs = [example['images'][0] for example in examples]
        image_inputs = [example['images'] for example in examples]

        # 1. 使用 Processor 进行 tokenize 和特征化
        batch = self.processor(
            text=texts,
            images=image_inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        )

        if not hasattr(self, "_printed_debug"):
            print("BATCH KEYS:", batch.keys())
            print("DEBUG pixel_values:", batch.get("pixel_values", None).shape)
            self._printed_debug = True

        # 2. 从消息中提取文本和图像信息
        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        
        # 3. 使用 Processor 进行 tokenize 和特征化
        for i, input_id_sequence in enumerate(input_ids):
            # 2.1. 找到 Assistant 回复的起始索引 (start_idx)
            start_idx = -1
            token_ids = input_id_sequence.tolist()
            
            # 从头开始遍历，寻找 <|im_start|>assistant 的 token 序列
            # 找到最后一个匹配项，因为我们只想训练最后一个 assistant 的回复
            current_start_idx = -1
            for idx in range(len(token_ids) - 2):
                # 检查 <|im_start|> (151644) 和 assistant (77091) 的序列
                if token_ids[idx] == self.im_start_token_id and token_ids[idx+1] == self.assistant_token_id:
                    current_start_idx = idx + 2 # 跳过 <|im_start|> assistant
                    
                    # 额外检查是否有换行符，如果有，则多跳一位
                    if idx + 2 < len(token_ids) and token_ids[idx+2] == self.newline_token_id:
                        current_start_idx += 1
                        
            # 如果找到 Assistant 的起始，则设置正确的起始索引
            if current_start_idx != -1:
                start_idx = current_start_idx
            else:
                # 警告：如果找不到，可能数据格式有问题，全部忽略
                labels[i, :] = self.ignore_index
                continue
            
            # 2.2. 应用掩码
            # 将 Assistant 回复之前的所有 Label 设为 -100
            labels[i, :start_idx] = self.ignore_index
            
            # 2.3. 将 Padding Token 的 Label 也设为 -100
            # 这里的 padding token ID 通常是 0 或 tokenizer.pad_token_id
            padding_mask = (labels[i] == self.processor.tokenizer.pad_token_id)
            labels[i][padding_mask] = self.ignore_index
            
        batch["labels"] = labels
        return batch

def prepare_clevrx_dataset(csv_path, image_folder, processor, output_dir="clevrx_datasets"):
    """准备ClevrX数据集,直接生成适合训练的格式"""
    
    os.makedirs(output_dir, exist_ok=True)
    train_output_path = os.path.join(output_dir, "train_noPrompt")
    eval_output_path = os.path.join(output_dir, "eval_noPrompt")
    # 读取CSV
    df = pd.read_csv(csv_path)
    print(f"原始数据行数: {len(df)}")
    
    processed_samples = []
    
    for _, row in df.iterrows():
        try:
            # 加载图像
            image_path = os.path.join(image_folder, row['file'])
            if not os.path.exists(image_path):
                print(f"图像文件不存在: {image_path}")
                continue
                
            image = Image.open(image_path).convert('RGB')
            
            prompt_text = (
                "You are a visual reasoning model. For the given image and question, "
                "output exactly ONE line in this CSV style (no extra text, no commentary, no line breaks):"
                "answer, explanation\n "
                "- <answer> must be ONE token/word (e.g., yes/no/color/number/one-word label)."
                "- <explanation> must be ONE sentence only, up to 35 words, briefly supporting the answer."
                "- Use no punctuation before the answer. Use a single comma as separator. Wrap explanation with double quotes only if it contains commas."
                "Example:\n"
                "yes, The small red sphere is the only red object located behind the cube."
                "no, There is no small sphere; the small red object is actually a cube."
                )
            # 创建对话格式
            conversation = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt_text
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": row['question']}
                    ]
                },
                {
                    "role": "assistant", 
                    "content": [
                        {"type": "text", "text": str(row['answer'])+ ", " + str(re.search(r"'(.*?)'",row['explanation']).group(1))}
                    ]
                }
            ]
            # 应用chat template生成训练文本
            text = processor.apply_chat_template(
                conversation, 
                tokenize=False, 
                add_generation_prompt=False
            )
            print(f"chat: {text}")
            
            processed_samples.append({
                "text": text,
                "images": [image]  # 保存图像用于后续处理
            })
            
        except Exception as e:
            print(f"处理样本 {row['id']} 时出错: {e}")
            continue
    
    print(f"成功处理样本数: {len(processed_samples)}")
    
    # 划分训练集和验证集
    from sklearn.model_selection import train_test_split
    train_samples, eval_samples = train_test_split(
        processed_samples, 
        test_size=0.1, 
        random_state=42
    )
    print("Waiting....")
    train_dataset = Dataset.from_list(train_samples)
    eval_dataset = Dataset.from_list(eval_samples)

    # --- 【新增保存逻辑】 ---
    print(f"正在保存训练集到: {train_output_path}")
    train_dataset.save_to_disk(train_output_path)
    print(f"正在保存验证集到: {eval_output_path}")
    eval_dataset.save_to_disk(eval_output_path)
    
    print("数据集保存完成!")
    # ---------------------------
    
    return train_dataset, eval_dataset

def load_clevrx_datasets(input_dir="clevrx_datasets"):
    """
    从磁盘加载之前保存的 ClevrX 训练集和验证集。
    
    Args:
        input_dir (str): 保存数据集的目录。
        
    Returns:
        tuple: (train_dataset, eval_dataset)
    """
    from datasets import load_from_disk
    print("Using the noPrompt Dataset")
    train_input_path = os.path.join(input_dir, "train_noPrompt")
    eval_input_path = os.path.join(input_dir, "eval_noPrompt")
    
    if not os.path.exists(train_input_path) or not os.path.exists(eval_input_path):
        raise FileNotFoundError(f"未找到数据集文件。请确保目录 {input_dir} 存在且包含 'train' 和 'eval' 子目录。")
    
    print(f"正在从 {train_input_path} 加载训练集...")
    train_dataset = load_from_disk(train_input_path)
    
    print(f"正在从 {eval_input_path} 加载验证集...")
    eval_dataset = load_from_disk(eval_input_path)
    
    print("数据集加载完成!")
    
    return train_dataset, eval_dataset

#Test Dataset
# --- 1. 数据加载和离线保存函数 (已更新) ---
def save_test_dataset(csv_path, image_folder, save_path):
    processed_samples = []
    from tqdm import tqdm
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader) # 读取所有行以使用 tqdm
        
        for row in tqdm(rows, desc="Processing CSV and Images"):
            # 检查 image_path
            image_path = os.path.join(image_folder, row['file'])
            
            # 加载图像
            image = Image.open(image_path).convert("RGB")
            # 构建要求 Answer 和 Explanation 的结构化 Prompt
            prompt_text = (
                "You are a visual reasoning model. For the given image and question, "
                "output exactly ONE line in this CSV style (no extra text, no commentary, no line breaks):"
                "answer, explanation\n "
                "- <answer> must be ONE token/word (e.g., yes/no/color/number/one-word label)."
                "- <explanation> must be ONE sentence only, up to 35 words, briefly supporting the answer."
                "- Use no punctuation before the answer. Use a single comma as separator. Wrap explanation with double quotes only if it contains commas."
                "Example:\n"
                "yes, The small red sphere is the only red object located behind the cube."
                "no, There is no small sphere; the small red object is actually a cube."
                )


            # Qwen-VL Chat Template 消息结构
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt_text
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt_text}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": ""}
                    ]
                }
            ]
            
            text = processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True # 这一步添加了 <|im_start|>assistant\n
            )
            processed_samples.append({
                "id": row['id'],
                "file": row['file'],
                "question": row['question'],
                "text": text, 
                "images": [image] 
            })
    
    # 3. 转换为 Dataset
    dataset = Dataset.from_list(processed_samples)
    dataset.save_to_disk(save_path)
    print(f"✅ 数据集已成功保存到{save_path}.")
    
    return dataset

def save_testInference_dataset(csv_path, image_folder, save_path):
    processed_samples = []
    from tqdm import tqdm
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader) # 读取所有行以使用 tqdm
        
        for row in tqdm(rows, desc="Processing CSV and Images"):
            # 检查 image_path
            image_path = os.path.join(image_folder, row['file'])
            
            # 加载图像
            image = Image.open(image_path).convert("RGB")
            # 构建要求 Answer 和 Explanation 的结构化 Prompt
            prompt_text = (
                "You are a visual reasoning model. For the given image and question, "
                "output exactly ONE line in this CSV style (no extra text, no commentary, no line breaks):"
                "answer, explanation\n "
                "- <answer> must be ONE token/word (e.g., yes/no/color/number/one-word label)."
                "- <explanation> must be ONE sentence only, up to 35 words, briefly supporting the answer."
                "- Use no punctuation before the answer. Use a single comma as separator. Wrap explanation with double quotes only if it contains commas."
                "Example:\n"
                "yes, The small red sphere is the only red object located behind the cube."
                "no, There is no small sphere; the small red object is actually a cube."
                )


            # Qwen-VL Chat Template 消息结构
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt_text
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": row['question']}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": ""}
                    ]
                }
            ]
            
            text = processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True # 这一步添加了 <|im_start|>assistant\n
            )
            processed_samples.append({
                "id": row['id'],
                "file": row['file'],
                "question": row['question'],
                "text": text, 
                "images": [image] 
            })
    
    # 3. 转换为 Dataset
    dataset = Dataset.from_list(processed_samples)
    dataset.save_to_disk(save_path)
    print(f"✅ 数据集已成功保存到{save_path}.")
    
    return dataset

def load_clevrx_Test_datasets(input_dir="clevrx_datasets"):
    from datasets import load_from_disk
    test_input_path = os.path.join(input_dir, "test")
    test_dataset = load_from_disk(test_input_path)
    print(f"数据集加载完成 in {test_input_path}!")
    return test_dataset

if __name__ == "__main__":
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    model_id = "Qwen/Qwen3-VL-2B-Instruct"
    processor = Qwen3VLProcessor.from_pretrained(model_id)

    # csv_path = "/home/s2510418/I491/custom_dataset/train_labels.csv"
    # image_folder = "/home/s2510418/I491/custom_dataset/train"
    # output_dir = "/home/s2510418/I491/custom_dataset/Qwen"
    # train_ds, eval_ds = prepare_clevrx_dataset(
    # csv_path=csv_path, 
    # image_folder=image_folder, 
    # processor=processor,
    # output_dir=output_dir)

    # csv_path = "/home/s2510418/I491/custom_dataset/test_non_labels.csv"
    # image_folder = "/home/s2510418/I491/custom_dataset/test"
    # save_path = "/home/s2510418/I491/custom_dataset/Qwen/test"
    # save_test_dataset(csv_path, image_folder, save_path)

    csv_path = "/home/s2510418/I491/custom_dataset/test_non_labels.csv"
    image_folder = "/home/s2510418/I491/custom_dataset/test"
    save_path = "/home/s2510418/I491/custom_dataset/Qwen/test_inference"
    save_testInference_dataset(csv_path, image_folder, save_path)
