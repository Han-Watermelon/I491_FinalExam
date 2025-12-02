import os
# from google.colab import userdata
from datasets import load_dataset
import torch
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from qwen_vl_utils import process_vision_info

# os.environ["HF_TOKEN"]  = userdata.get('HF_TOKEN')
from transformers import BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig
import trackio
from trl import SFTTrainer

#added by myself
from datasets import Dataset, DatasetDict
from dataset import *

from huggingface_hub import login
your_token # 替换为您的实际令牌
login(token=your_token)

# def generate_text_from_sample(model, processor, sample, max_new_tokens=1024, device="cuda"):
#     # Prepare the text input by applying the chat template
#     text_input = processor.apply_chat_template(
#         sample['messages'][1:2],  # Use the sample without the system message
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     # Process the visual input from the sample
#     image_inputs, _ = process_vision_info(sample['messages'])

#     # Prepare the inputs for the model
#     model_inputs = processor(
#         text=[text_input],
#         images=image_inputs,
#         return_tensors="pt",
#     ).to(device)  # Move inputs to the specified device

#     # Generate text with the model
#     generated_ids = model.generate(**model_inputs, max_new_tokens=max_new_tokens)

#     # Trim the generated ids to remove the input ids
#     trimmed_generated_ids = [
#         out_ids[len(in_ids):] for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
#     ]

#     # Decode the output text
#     output_text = processor.batch_decode(
#         trimmed_generated_ids,
#         skip_special_tokens=True,
#         clean_up_tokenization_spaces=False
#     )

#     return output_text[0]  # Return the first decoded output text


if __name__ == "__main__":

    # CSV文件路径和图像文件夹路径
    csv_path = "/home/s2510418/I491/custom_dataset/train_labels.csv"  # 替换为实际的CSV文件路径
    image_folder = "/home/s2510418/I491/custom_dataset/train/"       # 替换为实际的图像文件夹路径
    save_dir = "/home/s2510418/I491/custom_dataset/clevrx_processed"
    
    # 从CSV加载数据
    train_dataset, eval_dataset = load_clevrx_datasets(input_dir="/home/s2510418/I491/custom_dataset/Qwen/")
    # 转换为datasets格式

    model_id = "Qwen/Qwen3-VL-2B-Instruct"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16)
    
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config)
    processor = Qwen3VLProcessor.from_pretrained(model_id)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(eval_dataset)}")

    # Load model and tokenizer
    # Configure LoRA
    peft_config = LoraConfig(
        lora_alpha=16,
        lora_dropout=0.05,
        r=8,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",)
    
    qwen_collator = Qwen3VLDataCollator(processor)

    training_args = SFTConfig(
        output_dir="qwen3-vl-2b-instruct-noPrompt",  # Directory to save the model
        num_train_epochs=3,  # Number of training epochs
        per_device_train_batch_size=4,  # Batch size for training
        per_device_eval_batch_size=4,  # Batch size for evaluation
        gradient_accumulation_steps=8,  # Steps to accumulate gradients
        gradient_checkpointing_kwargs={"use_reentrant": False},  # Options for gradient checkpointing
        max_length=2048,
        # Optimizer and scheduler settings
        optim="adamw_torch_fused",  # Optimizer type
        learning_rate=2e-4,  # Learning rate for training
        # Logging and evaluation
        logging_steps=10,  # Steps interval for logging
        eval_steps=100,  # Steps interval for evaluation
        eval_strategy="steps",  # Strategy for evaluation
        save_strategy="steps",  # Strategy for saving the model
        save_steps=20,  # Steps interval for saving
        # Mixed precision and gradient settings
        bf16=True,  # Use bfloat16 precision
        max_grad_norm=0.3,  # Maximum norm for gradient clipping
        warmup_ratio=0.03,  # Ratio of total steps for warmup
        # Hub and reporting
        push_to_hub=True,  # Whether to push model to Hugging Face Hub
        report_to="trackio",  # Reporting tool for tracking metrics
        remove_unused_columns=False,
        dataset_text_field="text",
    )

    trackio.init(
    project="qwen3-vl-2b-instruct-trl-sft-ChartQA",
    name="qwen3-vl-2b-instruct-trl-sft-ChartQA",
    config=training_args,
    space_id=training_args.output_dir + "-trackio"
    )
    # print(f"train sample:{train_dataset[0])

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        data_collator=qwen_collator,
        # dataset_text_field="text",
        # processing_class=processor, #processing_class=processor 并非用于 Collator
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)

