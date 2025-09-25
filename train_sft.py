# Entrenamiento supervisado (instruction tuning / SFT) usando pares input->output en JSONL
# Uso: python train_sft.py --model_name mistralai/mistral-7b --jsonl instruct_pairs.jsonl --output_dir ./sft_out

import argparse
import jsonlines
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

parser = argparse.ArgumentParser()
parser.add_argument('--model_name', required=True)
parser.add_argument('--jsonl', required=True)
parser.add_argument('--output_dir', default='./sft_out')
parser.add_argument('--num_train_epochs', type=int, default=1)
parser.add_argument('--gradient_accumulation_steps', type=int, default=16)
args = parser.parse_args()

# Cargar datos
records = []
with jsonlines.open(args.jsonl) as reader:
    for obj in reader:
        prompt = obj['input']
        target = obj['output']
        records.append({'text': prompt + '\n' + target})

ds = Dataset.from_list(records)

# Tokenizer + model (como QLoRA)
tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(args.model_name, load_in_4bit=True, device_map='auto', trust_remote_code=True)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj','v_proj'], lora_dropout=0.05, bias='none')
model = get_peft_model(model, lora_config)

# tokenizar
def tok(examples):
    return tokenizer(examples['text'], truncation=True, max_length=2048)

ds = ds.map(tok, batched=True, remove_columns=['text'])

data_collator = lambda data: {'input_ids': [d['input_ids'] for d in data], 'attention_mask':[d['attention_mask'] for d in data], 'labels':[d['input_ids'] for d in data]}

training_args = TrainingArguments(
    output_dir=args.output_dir,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    num_train_epochs=args.num_train_epochs,
    fp16=True,
    logging_steps=50,
    save_total_limit=2,
    optim='paged_adamw_8bit'
)

trainer = Trainer(model=model, args=training_args, train_dataset=ds, data_collator=data_collator)
trainer.train()
model.save_pretrained(args.output_dir)
print('Saved SFT model to', args.output_dir)
