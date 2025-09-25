# Script: evaluacion básica: perplexity HF, BLEU/ROUGE para completado, classification metrics
# Uso ejemplo: python eval.py --model_path ./sft_out --test_file ./data/quijote_test.txt --task completion

import argparse
import math
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument('--model_path', required=True)
parser.add_argument('--test_file', required=True)
parser.add_argument('--task', choices=['perplexity','completion'], default='perplexity')
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map='auto', trust_remote_code=True)

with open(args.test_file, 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip()]

if args.task == 'perplexity':
    import torch
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for line in lines:
        enc = tokenizer(line, return_tensors='pt').to(model.device)
        with torch.no_grad():
            outputs = model(**enc, labels=enc['input_ids'])
            loss = outputs.loss.item()
        tokens = enc['input_ids'].numel()
        total_loss += loss * tokens
        total_tokens += tokens
    ppl = math.exp(total_loss / total_tokens)
    print('Perplexity:', ppl)

elif args.task == 'completion':
    from transformers import pipeline
    gen = pipeline('text-generation', model=model, tokenizer=tokenizer, device=0 if next(model.parameters()).is_cuda else -1)
    refs = lines[:200]
    gens = []
    for r in refs:
        prompt = r[:200]
        out = gen(prompt, max_new_tokens=100, do_sample=False)[0]['generated_text']
        gens.append(out[len(prompt):])
    import sacrebleu
    bleu = sacrebleu.corpus_bleu(gens, [refs])
    print('BLEU score:', bleu.score)

print('Eval finished')
