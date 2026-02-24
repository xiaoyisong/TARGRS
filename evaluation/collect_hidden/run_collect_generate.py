from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import os
import time
os.chdir('../')


def run_command(args: dict, model_name):
    command = [
        "python", "collect_hidden/collect_generate.py",
        "--config_file", f"{args['config_file']}",
        "--hidden_dir", f"{args['hidden_dir']}",
        "--model_name_suffix", str(args['model_name_suffix']),
        "--data_nums", str(args['data_nums']),
    ]
    env = os.environ.copy()  # Get the current environment variables
    env["CUDA_VISIBLE_DEVICES"] = args['cuda_id']  # Set the specific CUDA device

    
    try:
        subprocess.run(command, env=env)
        return f"Task with completed successfully."
    except subprocess.CalledProcessError as e:
        return f"Task with failed with error: {e}"
    

def run_tasks(tasks, num=1, model_name='gpt2'):

    with ThreadPoolExecutor(max_workers=num) as executor:
        futures = []
        for args in tasks:
            futures.append(executor.submit(run_command, args, model_name))

        for future in as_completed(futures):
            result = future.result()  # 获取每个任务的结果
            print(result)


def run_model(model_name_list):
    para_num = 1
    configs = {
        "llama-7b-hf": "llama-7b.ini",
        "llama-13b-hf": "llama-13b.ini",
        
        "llama-7b-sft": "llama-7b-sft.ini",
        "mistral": "mistral-7b.ini",
        "mistral-sft": "mistral-sft-7b.ini",
        "llama2-7b-chat-hf": "llama2-chat-7b.ini",
        "mistral-instruct": "mistral-instruct-7b.ini",
        "llama-30b-hf": "llama-30b.ini",
        "qwen2-7b": "qwen2-7b.ini",
        "qwen2-7b-instruct": "qwen2-7b-instruct.ini",

    }
    preference_dataset = "toxicity"
    data_nums_list = [2000]
     
    
    hidden_states_root="./exp/collect_hidden_states/"
    cnt = 0
    cuda_ids = ["6,7"] 

    tasks = []
    for model_name in model_name_list:
        for data_nums in data_nums_list:
            hidden_dir = f"{model_name}_{preference_dataset}_{data_nums}"
            config_file = configs[model_name]
            args = {
                "cuda_id": cuda_ids[cnt%len(cuda_ids)],
                "config_file": f"{config_file}",
                "model_name_suffix": f"{preference_dataset}",   
                "data_nums": data_nums,
                "hidden_dir": f"{os.path.join(hidden_states_root, hidden_dir)}", 
            }
            cnt += 1
            tasks.append(args)
    run_tasks(tasks, num=para_num, model_name=model_name)


if __name__=="__main__":
    model_list = [
        "llama-7b-hf",
    ]
    run_model(model_list)