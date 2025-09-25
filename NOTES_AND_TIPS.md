Consejos rápidos:
- En Colab T4: usa load_in_4bit + LoRA + gradient_accumulation para entrenar 7B.
- Guarda adaptadores LoRA (pesos pequeños) para deploy rápido en inference (model + adapter load).
- Haz un dev set humano-curado de 500-2000 ejemplos para evaluar SFT.
- Para NER/Token tasks, convierte a formato CoNLL y usa token classification heads (no causal LM).
- Si la VRAM falla: reducir block_size, aumentar gradient_accumulation_steps, usar offload_cpu/o sharded training.
