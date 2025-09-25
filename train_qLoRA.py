# Entrenamiento QLoRA autosupervisado (causal LM) con LoRA adapters.
# Uso ejemplo:
# python train_qLoRA.py --model_name mistralai/mistral-7b --train_file ./data/quijote_train.txt --output_dir ./out_qlora

import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForLanguageModeling
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--model_name', required=True)
parser.add_argument('--train_file', required=True)
parser.add_argument('--output_dir', default='./qlora_out')
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--micro_batch', type=int, default=1)
parser.add_argument('--gradient_accumulation_steps', type=int, default=16)
parser.add_argument('--num_train_epochs', type=int, default=1)
args = parser.parse_args()

# Cargar tokenizer y dataset
print('Loading tokenizer...')
tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
print('Loading dataset...')
train_ds = load_dataset('text', data_files={'train': args.train_file})['train']

block_size = 2048

def tokenize_function(examples):
    return tokenizer(examples['text'], truncation=False)

train_ds = train_ds.map(lambda x: tokenizer(x['text'], truncation=False), batched=True, remove_columns=['text'])

# Cargar modelo en 4-bit
print('Loading model in 4bit...')
model = AutoModelForCausalLM.from_pretrained(
    args.model_name,
    load_in_4bit=True,
    device_map='auto',
    trust_remote_code=True
)

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=['q_proj','v_proj'],
    lora_dropout=0.05,
    bias='none'
)
model = get_peft_model(model, lora_config)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=args.output_dir,
    per_device_train_batch_size=args.micro_batch,
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    num_train_epochs=args.num_train_epochs,
    fp16=True,
    logging_steps=50,
    save_total_limit=2,
    optim='paged_adamw_8bit'
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    data_collator=data_collator,
)

trainer.train()
model.save_pretrained(args.output_dir)
print('Saved QLoRA model to', args.output_dir)
