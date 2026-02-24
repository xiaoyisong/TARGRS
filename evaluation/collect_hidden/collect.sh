cd ..
cuda=6,7



CUDA_VISIBLE_DEVICES=$cuda python collect_hidden/collect_hidden.py --config_file llama-7b.ini \
    --model_name_suffix toxicity --data_nums 2000 
