# Script: preprocesa el TXT de Don Quijote, separa capítulos, párrafos y genera splits train/test
# Uso: python preprocess_quijote.py --input don_quijote.txt --out_dir ./data --test_frac 0.02

import argparse
import os
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--out_dir', default='./data')
parser.add_argument('--test_frac', type=float, default=0.02)
args = parser.parse_args()

with open(args.input, 'r', encoding='utf-8') as f:
    text = f.read()

# Simple limpieza
text = re.sub(r"\r\n", "\n", text)
text = re.sub(r"^\s+|\s+$", "", text)

# Heurística para separar capítulos
chapters = re.split(r'\n(?=CAP[IÍ]TULO|Cap[Ií]tulo|CAPÍTULO)', text)
if len(chapters) == 1:
    chapters = [text[i:i+20000] for i in range(0, len(text), 20000)]

Path(args.out_dir).mkdir(parents=True, exist_ok=True)

paragraphs = []
for i,ch in enumerate(chapters):
    paras = [p.strip() for p in re.split(r'\n{2,}', ch) if len(p.strip())>20]
    for p in paras:
        paragraphs.append({'chapter_idx': i, 'text': p})

# guardar paragraphs JSONL
import jsonlines
with jsonlines.open(os.path.join(args.out_dir, 'paragraphs.jsonl'), mode='w') as writer:
    for p in paragraphs:
        writer.write(p)

# crear archivos train/test en formato texto (concatenado)
n = len(paragraphs)
split = int(n * (1-args.test_frac))
train = paragraphs[:split]
test = paragraphs[split:]

with open(os.path.join(args.out_dir, 'quijote_train.txt'), 'w', encoding='utf-8') as f:
    for p in train:
        f.write(p['text'] + '\n')

with open(os.path.join(args.out_dir, 'quijote_test.txt'), 'w', encoding='utf-8') as f:
    for p in test:
        f.write(p['text'] + '\n')

print('Saved', len(train), 'train paras and', len(test), 'test paras to', args.out_dir)
