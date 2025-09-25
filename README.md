# Don Quijote — Finetune & Deployment Scripts (≤7B models, T4-friendly)

This archive contains scripts and instructions to run a full pipeline:
- Preprocessing of Don Quijote (split chapters/paragraphs)
- Heuristic QA pair generation and conversion to instruction format
- Autosupervised fine-tune (QLoRA) and supervised SFT (LoRA) examples
- Evaluation scripts (perplexity, BLEU)
- KenLM baseline build script
- FAISS-based semantic search indexer
- Instructions for attention visualization (BertViz)
- Instructions for converting HF checkpoints to GGUF and deploying in Ollama
- FastAPI template to serve your fine-tuned model locally

IMPORTANT: The zip DOES NOT include model weights. You must download the base model (Mistral-7B, LLaMA-7B, Qwen-7B, etc.) separately and run the training scripts to produce adapted weights or adapters.

## Folder structure (after extraction)
- requirements.txt
- preprocess_quijote.py
- generate_qa_heuristic.py
- create_instruction_pairs.py
- train_qLoRA.py
- train_sft.py
- eval.py
- kenlm_build.sh
- faiss_index.py
- bertviz_instructions.md
- convert_to_gguf_instructions.txt
- ollama_deploy_instructions.md
- serve_fastapi.py
- NOTES_AND_TIPS.md

## Quickstart (Colab / Linux)
1. Open a Colab notebook and set Runtime -> GPU -> **Tesla T4**.
2. Upload `don_quijote.txt` to `/content/` or mount Google Drive.
3. Install dependencies (run in Colab cell):
   ```bash
   !pip install -r /content/Quijote_Finetune_Deployment_Scripts/requirements.txt
   pip install -U sentence-transformers faiss-cpu
   ```
   Note: `faiss-cpu` and `kenlm` may need special installation steps on some platforms.

4. Preprocess the text:
   ```bash
   python /content/Quijote_Finetune_Deployment_Scripts/preprocess_quijote.py --input /content/don_quijote.txt --out_dir ./data --test_frac 0.02
   ```

5. Generate QA pairs (heuristic):
   ```bash
   python /content/Quijote_Finetune_Deployment_Scripts/generate_qa_heuristic.py --paragraphs ./data/paragraphs.jsonl --out ./data/qa_pairs.jsonl
   python /content/Quijote_Finetune_Deployment_Scripts/create_instruction_pairs.py --qa ./data/qa_pairs.jsonl --out ./data/instruct_pairs.jsonl
   ```

6. Train QLoRA (autosupervised LM) — example using Mistral-7B:
   ```bash
   python /content/Quijote_Finetune_Deployment_Scripts/train_qLoRA.py --model_name mistralai/mistral-7b --train_file ./data/quijote_train.txt --output_dir ./out_qlora --num_train_epochs 1 --gradient_accumulation_steps 16
   ```

7. Or train SFT (supervised instruction tuning) with the generated JSONL pairs:
   ```bash
   python /content/Quijote_Finetune_Deployment_Scripts/train_sft.py --model_name mistralai/mistral-7b --jsonl ./data/instruct_pairs.jsonl --output_dir ./out_sft --num_train_epochs 1 --gradient_accumulation_steps 16
   ```

8. Evaluate perplexity and completion BLEU:
   ```bash
   python /content/Quijote_Finetune_Deployment_Scripts/eval.py --model_path ./out_sft --test_file ./data/quijote_test.txt --task perplexity
   python /content/Quijote_Finetune_Deployment_Scripts/eval.py --model_path ./out_sft --test_file ./data/quijote_test.txt --task completion
   ```

9. Build KenLM (on Linux) — example steps:
   ```bash
   # compile kenlm (only Linux/VM)
   git clone https://github.com/kpu/kenlm.git
   cd kenlm && mkdir build && cd build && cmake .. && make -j 4
   ~/kenlm/build/bin/lmplz -o 3 < ./data/quijote_train.txt > quijote_3gram.arpa
   ~/kenlm/build/bin/build_binary quijote_3gram.arpa quijote_3gram.binary
   ```

10. Index with FAISS for semantic search:
   ```bash
   python /content/Quijote_Finetune_Deployment_Scripts/faiss_index.py --paragraphs ./data/paragraphs.jsonl --out index.faiss
   ```

11. Convert and deploy in Ollama (conceptual):
   - Export HF checkpoint (model.save_pretrained) from training output.
   - Convert to GGUF following llama.cpp or convert script instructions (see convert_to_gguf_instructions.txt).
   - Register and run with Ollama as per ollama docs (see ollama_deploy_instructions.md).

## Notes and tips
- For Colab Free the session can be short; consider Colab Pro / Pro+ or a VM if you need longer runs.
- Always backup your LoRA adapters and intermediate outputs to Google Drive.
- The scripts assume Spanish NLP models (spaCy 'es_core_news_sm'); install `python -m spacy download es_core_news_sm` if needed.

## License & credits
- Don Quijote text is public domain.
- The scripts are provided as-is for research and educational use.
