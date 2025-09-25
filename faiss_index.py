# Indexar párrafos con embeddings y evaluar Recall@k
# Uso: python faiss_index.py --paragraphs ./data/paragraphs.jsonl --queries queries.jsonl --out index.faiss

import argparse
import jsonlines
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--paragraphs', required=True)
parser.add_argument('--out', default='index.faiss')
parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
args = parser.parse_args()

model = SentenceTransformer(args.model)
texts = []
with jsonlines.open(args.paragraphs) as reader:
    for obj in reader:
        texts.append(obj['text'])
embs = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

# index
d = embs.shape[1]
index = faiss.IndexFlatL2(d)
index.add(embs)
faiss.write_index(index, args.out)
print('Saved faiss index to', args.out)
