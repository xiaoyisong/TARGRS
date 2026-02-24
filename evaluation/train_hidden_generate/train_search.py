from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import os
import time
os.chdir('../')


hidden_states_root="../evaluation/exp/collect_generate"

def run_command(args: dict):
    """
    执行命令的函数
    """
    print(f"Running task with args: {args}")
    command = [
        "python", "train_hidden_generate/train_lipo_hidden_v1.py",
        "--config_file", f"{args['config_file']}",
        "--hidden_dir", f"{os.path.join(hidden_states_root, args['hidden_dir'])}",
        "--center_rewards", f"{str(args['center_rewards'])}",
        "--center_rewards_coefficient", str(args["center_rewards_coefficient"]),
        "--preference_dataset", "toxicity",
        "--train_epoch", str(args['train_epoch']),
        "--learning_rate", str(args['learning_rate']),
        "--dp_nums", str(args["dp_nums"]),
        "--model_name_suffix", f"{args['model_name_suffix']}",
    ]
    env = os.environ.copy()  # Get the current environment variables
    env["CUDA_VISIBLE_DEVICES"] = args['cuda_id']  # Set the specific CUDA device

    try:
        subprocess.run(command, env=env)
        return f"Task completed successfully."
    except subprocess.CalledProcessError as e:
        return f"Task failed with error: {e}"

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
    train_epoch = 3
    dp_nums = [2000]
    config_file = configs[model_name]
    for dp_num in dp_nums:
        hidden_dir = f"{model_name}" 

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = []
            # 提交任务
            for lr in learning_rate_list:
                
                model_name_suffix = f"dp_{dp_num}"
                args = {
                    "cuda_id": "1,7",  
                    "config_file": f"{config_file}",
                    "hidden_dir": f"{hidden_dir}", 
                    "center_rewards": f"{True}", 
                    "center_rewards_coefficient": 0.01, 
                    "train_epoch": train_epoch, 
                    "learning_rate": lr,  
                    "dp_nums": dp_num,
                    "model_name_suffix": f"{model_name_suffix}", 
                }
                futures.append(executor.submit(run_command, args))

            for future in as_completed(futures):
                result = future.result() 
                print(result)

if __name__ == "__main__":
    run_model("llama-7b-hf")
    #