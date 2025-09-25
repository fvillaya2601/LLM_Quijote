# Convierte QA pairs y otros a formato instruction->completion para SFT
# Uso: python create_instruction_pairs.py --qa qa_pairs.jsonl --out instruct_pairs.jsonl

import argparse
import jsonlines

parser = argparse.ArgumentParser()
parser.add_argument('--qa', required=True)
parser.add_argument('--out', default='instruct_pairs.jsonl')
args = parser.parse_args()

with jsonlines.open(args.qa) as reader, jsonlines.open(args.out, mode='w') as writer:
    for obj in reader:
        instruction = f"Responde brevemente la siguiente pregunta basada en el texto. \n\nTexto: {obj['input']}\n\nPregunta: {obj.get('question', 'Pregunta no disponible')}"
        completion = obj['output']
        writer.write({'input': instruction, 'output': completion})

print('Instruction pairs saved to', args.out)
