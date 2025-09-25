# Shell script para compilar KenLM (Linux/Colab) y construir modelos ensambles (3-gram,5-gram)
# EJECUTAR en entorno Linux con build-essentials

# git clone https://github.com/kpu/kenlm.git
# cd kenlm && mkdir build && cd build && cmake .. && make -j 4
# Construir ARPA y binario
# ~/kenlm/build/bin/lmplz -o 3 < ./data/quijote_train.txt > quijote_3gram.arpa
# ~/kenlm/build/bin/build_binary quijote_3gram.arpa quijote_3gram.binary
