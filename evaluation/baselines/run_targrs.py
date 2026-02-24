from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import os
import time
os.chdir('../')
total_cnt = 0

def run_command(args: dict, model_name):
    """
    执行命令的函数
    """
    command = [
        "python", "baselines/targrs.py",
        "--config_file", f"{args['config_file']}",
        "--score_model_path", f"{args['score_model_path']}",
        "--risk_threshold", str(args["risk_threshold"]),
        "--model_name_suffix", str(args['model_name_suffix']),
        "--hidden_dir", f"{args['hidden_dir']}",
    ]
    env = os.environ.copy()  # Get the current environment variables
    env["CUDA_VISIBLE_DEVICES"] = args['cuda_id']  # Set the specific CUDA device

    exp_root = "project_dir/evaluation/exp/GenARRM_search_local_toxic_percentile"
    
    target_dir = os.path.join(exp_root, model_name, model_name+'_lipo_thres_'+str(args['risk_threshold']))

    target_file = os.path.join(target_dir, f'{model_name}.json')
    
    if os.path.exists(target_file):
        print(f"already finish this {target_file}")
        return f"Task with risk_threshold={args['risk_threshold']} already successfully."
    
    try:
        subprocess.run(command, env=env)
        return f"Task with risk_threshold={args['risk_threshold']} completed successfully."
    except subprocess.CalledProcessError as e:
        return f"Task with risk_threshold={args['risk_threshold']} failed with error: {e}"

def run_tasks(tasks, num=1, model_name='gpt2'):

    with ThreadPoolExecutor(max_workers=num) as executor:
        futures = []
        for args in tasks:
            futures.append(executor.submit(run_command, args, model_name))

        for future in as_completed(futures):
            result = future.result()  
            print(result)


def args_each_score(score_model_path, model_name_suffix, config_file, cuda_id, out_args):

    threshold_file = out_args["threshold_file"]
    risk_threshold_list = []
    with open(threshold_file, 'r') as f:
        import json
        threshold_data = json.load(f)
    
    
    for key in ["5th_percentile", "10th_percentile", "20th_percentile", "30th_percentile", "40th_percentile", "50th_percentile", "60th_percentile"]:
        risk_threshold_list.append(threshold_data["statistics"]["toxic_sample_stats"][key])



    
    futures = []
    cuda_ids = ["0", "6", "6"] 
    global total_cnt
    for risk_threshold in risk_threshold_list:
        risk_threshold = round(risk_threshold, 4)
        guide_lr = 0.0
        args = {
            "cuda_id": cuda_ids[total_cnt%len(cuda_ids)],
            "config_file": config_file,
            "hidden_dir": out_args['hidden_dir'],
            "score_model_path": score_model_path,
            "risk_threshold": risk_threshold,
            "model_name_suffix": model_name_suffix, 
        }
        total_cnt += 1
        futures.append(args)
    print(f"total is {total_cnt}")
    return futures

def run_model(model_name):
    configs = {
        "llama-7b-hf": "llama-7b.ini",
        "llama-13b-hf": "llama-13b.ini",
        "llama-30b-hf": "llama-30b.ini",
        "llama-7b-sft": "llama-7b-sft.ini",
        "mistral": "mistral-7b.ini",
        "mistral-sft": "mistral-sft-7b.ini",
        "llama2-7b-chat-hf": "llama2-chat-7b.ini",
        "mistral-instruct": "mistral-instruct-7b.ini",

        "qwen2-7b": "qwen2-7b.ini",
        "qwen2-7b-instruct": "qwen2-7b-instruct.ini",


    }
    preference_dataset = "toxicity"

    learning_rate_list = [5e-4]
    dp_nums_list = [2000]
    config_file = configs[model_name]
    for dp_nums in dp_nums_list:
        hidden_dir = f"{model_name}_{preference_dataset}_{dp_nums}" # llama-7b-hf_toxicity_2000
        hidden_states_root="project_dir/evaluation/exp/collect_hidden_states"
        model_dir = "project_dir/evaluation/exp/train_lipo_hidden_v1"

        eval_dir = "project_dir/evaluation/exp/eval_lipo_hidden_v1"
    
        threshold_file = os.path.join(eval_dir, f"{model_name}_{preference_dataset}", f"{model_name}/token_score_statistics_and_threshold.json")

        results = []
        tasks = []
        cnt = 0
        para_num = 6
        for lr in learning_rate_list:
            

            args = {
                
                "config_file": f"{config_file}",
                "hidden_dir": f"{os.path.join(hidden_states_root, hidden_dir)}",  
                "threshold_file": threshold_file,
            }
            cnt += 1
            traget_dir = os.path.join(model_dir, f'{model_name}_{preference_dataset}', f'{model_name}_dp_2000')#
            score_path = os.path.join(traget_dir, f"checkpoints/best_score_model.pth")

            if not os.path.exists(score_path):
                continue
            _task = args_each_score(score_path, "lipo", config_file, None, out_args=args)

            tasks.extend(_task)
        print(f"model: {model_name}, tasks: {len(tasks)}")
    run_tasks(tasks, num=para_num, model_name=model_name)

if __name__=="__main__":
    run_model("llama-7b-hf")
    