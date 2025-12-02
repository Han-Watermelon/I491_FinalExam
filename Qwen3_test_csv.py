import os
import torch
import json
import csv
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor, BitsAndBytesConfig
from datasets import Dataset
from tqdm import tqdm
from PIL import Image
from qwen_vl_utils import process_vision_info
from dataset import load_clevrx_Test_datasets
from huggingface_hub import notebook_login
notebook_login()
import re

def generate_text_from_sample(model, processor, sample, max_new_tokens=1024, device="cuda"):
    # Prepare the text input by applying the chat template
    text_input = processor.apply_chat_template(
        sample['messages'][1:2],  # Use the sample without the system message
        tokenize=False,
        add_generation_prompt=True
    )

    # Process the visual input from the sample
    image_inputs, _ = process_vision_info(sample['messages'])

    # Prepare the inputs for the model
    model_inputs = processor(
        text=[text_input],
        images=image_inputs,
        return_tensors="pt",
    ).to(device)  # Move inputs to the specified device

    # Generate text with the model
    generated_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens)

    # Trim the generated ids to remove the input ids
    trimmed_generated_ids = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    # Decode the output text
    output_text = processor.batch_decode(
        trimmed_generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output_text[0]

def run_inference_on_sample(model, processor, sample, device="cuda"):
    """
    Runs the Qwen3-VL generation process using the logic provided in the prompt.
    """
    max_new_tokens = 64
    # full_text = sample['text'] 
    # image = sample['images'][0]

    # # 3. 准备模型输入
    # # processor 负责将 text 和 images 结合起来生成模型输入张量
    # print(f"Test Image: {[[image]]}")
    # print(f"messages: {messages}")
    model_inputs = processor(
        # text= text,
        text=sample["text"],
        images= sample["images"],
        return_tensors="pt",
    ).to(device)

    # # 4. 移动到设备并生成
    # inputs = {k: v.to(device) for k, v in model_inputs.items()}
    
    with torch.no_grad():
        generated_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens, 
        temperature=0.4,           # 更低的温度
        top_p=0.8,                 # 更紧凑的采样范围
        do_sample=True)
    # print(f"generated: {generated_ids}")
    # 5. 修剪和解码
    generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(model_inputs['input_ids'], generated_ids)]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()

    cleaned_output = output_text.strip().replace('```json', '').replace('```', '')
    
    # 提取字段
    parsed_json = robust_json_extract(cleaned_output)
    answer = parsed_json.get("answer", "")
    explanation = parsed_json.get("explanation", "")
    
        
    return answer, explanation

def robust_json_extract(text):
    """
    从模型输出 text 中提取并修复 JSON,即使 JSON 不完整或带噪声。
    """
    if not text:
        return {"answer": "", "explanation": ""}

    # 正常情况：有逗号
    if "," in text:
        parts = text.split(",", 1)
        answer = parts[0].strip()
        explanation = parts[1].strip()
        return {"answer": answer, "explanation": explanation}

    # 没有逗号：如果是一个单词 → answer
    if " " not in text:
        return {"answer": text, "explanation": ""}

    # 没有逗号：如果是句子 → 第一个词是 answer，后面全部算 explanation
    first_word, rest = text.split(" ", 1)
    return {"answer": first_word.strip(), "explanation": rest.strip()}

def main():
    # 请根据您的实际路径修改
    # TEST_CSV_PATH = "/home/s2510418/I491/custom_dataset/test_non_labels.csv" # 您的无标签测试集 CSV 
    TEST_CSV_PATH = "/home/s2510418/I491/custom_dataset/test_non_labels.csv"
    
    # 模型配置
    MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
    MODEL_PATH = "/home/s2510418/I491/qwen3-vl-2b-instruct-trl-sft-ChartQA/" 
    OUTPUT_FILE = "qwen3_noPrompt_v4.2.csv" 
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 1. 加载数据集 ---
    print(f"🚀 正在加载无标签测试数据集: {TEST_CSV_PATH}")
    test_dataset = load_clevrx_Test_datasets(input_dir="/home/s2510418/I491/custom_dataset/Qwen/")
    print(f"✅ 测试集大小: {len(test_dataset)}")
    
    if len(test_dataset) == 0:
        print("数据集为空，退出。")
        return

    # --- 2. 加载模型和处理器 (使用您的配置) ---
    print(f"🚀 正在加载模型: {MODEL_PATH}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    # 检查是否加载 LoRA 适配器（与您的训练代码兼容）
    # if MODEL_PATH != MODEL_ID and os.path.exists(os.path.join(MODEL_PATH, "adapter_config.json")):
    #     from peft import PeftModel
    #     base_model = Qwen3VLForConditionalGeneration.from_pretrained(
    #         MODEL_ID, device_map="auto", torch_dtype=torch.bfloat16, quantization_config=bnb_config
    #     )
    #     model = PeftModel.from_pretrained(base_model, MODEL_PATH).merge_and_unload() # 融合权重
    #     print("✅ 成功加载并融合 LoRA 适配器。")
    # else:
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config
    )
    
    adapter_path = "shuhan1206/qwen3-vl-2b-instruct-trl-sft-ChartQA"
    model.load_adapter(adapter_path)
    print("Finish Model Loading....")
    model.eval() # 切换到评估模式
    processor = Qwen3VLProcessor.from_pretrained(MODEL_ID)
    print("✅ 模型和处理器加载完成。")

    # --- 3. 运行推理 ---
    results = []
    print("🚀 开始在测试集上进行生成...")

    for sample in tqdm(test_dataset):
        # try:
        # 1. 调用您的推理逻辑
        answer, explanation = run_inference_on_sample(model, processor, sample, device=DEVICE)
        
        # 2. 解析 Answer 和 Explanation
        print(f"🚀🚀🚀answer, explanation: {answer, explanation}\n")


        results.append({
            "id": sample['id'],
            # "file": sample['file'],
            # "question": sample['question'],
            "answer": answer,
            "explanation": explanation,
        })
    # --- 4. 存储结果 ---
    print(f"💾 推理完成。正在保存结果到: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["id", "answer", "explanation",]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("✅ 结果保存成功。")

if __name__ == "__main__":
    main()