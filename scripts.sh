python process_tokenizer.py --manifest=/path/to/manifest.json \
         --data_root="processed" \
         --vocab_size=1024 \
         --no_lower_case \
         --tokenizer="bpe"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python finetune.py