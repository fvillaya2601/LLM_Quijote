# Plantilla de servidor que puede cargar adaptadores LoRA (HF) y servir endpoint /generate
# Uso: uvicorn serve_fastapi:app --host 0.0.0.0 --port 8000 --workers 1

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

app = FastAPI()

class Req(BaseModel):
    prompt: str
    max_new_tokens: int = 150

MODEL_PATH = './sft_out'  # cambiar

print('Loading model...')
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map='auto', trust_remote_code=True)
except Exception as e:
    print('Error loading model:', e)

@app.post('/generate')
async def generate(req: Req):
    input_ids = tokenizer(req.prompt, return_tensors='pt').input_ids.to(model.device)
    out = model.generate(input_ids, max_new_tokens=req.max_new_tokens)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return {'text': text}
