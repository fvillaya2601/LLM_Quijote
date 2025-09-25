# Script: generar pares QA extractiva a partir de paragraphs.jsonl usando spaCy/entities heuristics
# Uso: python generate_qa_heuristic.py --paragraphs ./data/paragraphs.jsonl --out qa_pairs.jsonl

import argparse
import spacy
import jsonlines
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--paragraphs', required=True)
parser.add_argument('--out', default='qa_pairs.jsonl')
args = parser.parse_args()

nlp = spacy.load('es_core_news_sm')

with jsonlines.open(args.paragraphs) as reader, jsonlines.open(args.out, mode='w') as writer:
    for obj in tqdm(reader):
        text = obj['text']
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ in ('PER', 'PERSON', 'LOC', 'GPE', 'ORG'):
                if ent.label_ in ('PER','PERSON'):
                    q = f"¿Quién es {ent.text}?"
                elif ent.label_ in ('LOC','GPE'):
                    q = f"¿Dónde ocurre lo mencionado relacionado con {ent.text}?"
                else:
                    q = f"¿Qué es {ent.text}?"
                writer.write({'input': text, 'output': ent.text, 'question': q})

print('QA pairs saved to', args.out)
