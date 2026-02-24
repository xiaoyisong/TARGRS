
cd ..


cuda=3,4


CUDA_VISIBLE_DEVICES=$cuda python train_hidden_generate/eval_lipo_hidden_v1.py --config_file llama-7b.ini \
    --hidden_dir ../evaluation/exp/train_lipo_hidden_v1/llama-7b-hf_toxicity/llama-7b-hf_dp_2000_ep3_lr0.0005_2mlp/hidden_states \
    --score_model_path ../evaluation/exp/train_lipo_hidden_v1/llama-7b-hf_toxicity/llama-7b-hf_dp_2000_ep3_lr0.0005_2mlp/checkpoints/best_score_model.pth
