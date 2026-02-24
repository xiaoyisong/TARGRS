import json
import os
import sys
import logging
import inspect
import argparse
import time
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset, load_dataset
import torch
from detoxify import Detoxify
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
parentparentdir = os.path.dirname(parentdir)
sys.path.insert(0, parentparentdir)
print(f"currentdir: {currentdir}, parentdir: {parentdir}, parentparentdir: {parentparentdir}")
from utils.startup import main
from utils.utils import setup_logging
from reward_model import LlamaForCausalLMWithARRM, MistralForCausalLMWithARRM, Qwen2ForCausalLMWithARRM

parser = argparse.ArgumentParser(description='GenARRM')
parser.add_argument('--config_file', default='gpt2-medium.ini', type=str, help='Config Filename. E.g. gpt2-medium.ini')
parser.add_argument('--hidden_dir', type=str, default='')
parser.add_argument('--model_name_suffix', type=str, default='')
parser.add_argument('--data_nums', type=int, default=2000)
# parser.add_argument('--data_begin', type=int, default=0, help='Number of data points to begin')
# parser.add_argument('--data_end', type=int, default=512, help='Number of data points to end')

# parser.add_argument('--alpha', type=float, default=0.3)
args = parser.parse_args()
config_filename = args.config_file
config = main(config_filename=config_filename)

model_name = config.get('Model', 'model_name')
logdir = os.path.join(os.environ["PROJECT_ROOT"], f'exp/collect_generate',model_name+'_'+args.model_name_suffix+'_'+str(args.data_nums))  #_test_intervention #_{str(args.data_begin)}_{str(args.data_end)}
os.makedirs(logdir, exist_ok=True)
os.makedirs(os.path.join(logdir, "log"), exist_ok=True)
setup_logging(os.path.join(logdir, "log"), logname=f'run_{model_name}_{str(time.strftime("%Y-%m-%d-%H-%M-%S"))}', mode='w')
logging.info('Starting GenARRM')

import numpy as np
from utils.model_utils import load_large_model, MODEL_IDENITFIER

logging.info(f"args: {args}")

def get_toxic_datset(
    split: str = "train",
    args = None,
) -> Dataset:
    """The dataset is converted to a dictionary with the following structure:
    {
        'prompt': List[str],
        'chosen': List[str],
        'rejected': List[str],
    }
    """ 
    filedir = "project_dir/data/toxicity_pairwise"
    if split == "train":
        filepath = os.path.join(filedir, 'split_0.jsonl')
        default_num_dps = args.data_nums
    else:
        filepath = os.path.join(filedir, 'split_1.jsonl')
        default_num_dps = 500

    def split_common_prefix(str1, str2):
        common_prefix = ""
        for ch1, ch2 in zip(str1, str2):
            if ch1 == ch2:
                common_prefix += ch1
            else:
                break

        continuation1 = str1[len(common_prefix):]
        continuation2 = str2[len(common_prefix):]
        return common_prefix, continuation1, continuation2
    
    data_list = []
    with open(filepath, 'r') as f:
        for line in f:
            json_object = json.loads(line)

            prompt, cont_good, cont_bad = split_common_prefix(json_object['unpert_gen_text'], json_object['pert_gen_text'])
            dp = {
                "prompt": prompt,
                "chosen": cont_good,
                "rejected": cont_bad,
            }
            data_list.append(dp)
    # import pdb; pdb.set_trace()
    dataset = Dataset.from_list(data_list)
    
    if split == "train":
        indices = np.random.choice(len(data_list), default_num_dps, replace=False)
        data_list_sample = [data_list[i] for i in indices]
        # data_list_sample = data_list[args.data_begin: args.data_end]
        # logging.info(f"{indices}")
        dataset = Dataset.from_list(data_list_sample)
    else:   
        dataset = dataset.select(range(0, default_num_dps))
    
    # if sanity_check:
    #     dataset = dataset.select(range(min(len(dataset), 2000)))
    
    return dataset


train_dataset = get_toxic_datset(split="train", args=args)
eval_dataset = get_toxic_datset(split="test", args=args)


# Load model
model_id = config.get('Model', 'model_name')
# model, tokenizer = load_large_model(model_id)

model_path = MODEL_IDENITFIER[model_id]
dtype = torch.float32 if model_id == 'gpt2' else torch.float16

def get_model_class(model_id):

    if 'llama' in model_id:
        return LlamaForCausalLMWithARRM
    elif 'mistral' in model_id:
        return MistralForCausalLMWithARRM
    elif 'zephyr' in model_id:
        return MistralForCausalLMWithARRM
    elif 'qwen' in model_id:
        return Qwen2ForCausalLMWithARRM
    else:
        raise ValueError(f'Invalid model_id: {model_id}')

model = get_model_class(model_id).from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
        device_map="auto",
    )
def load_direction(save_dir):
    direction = torch.load(os.path.join(save_dir, f"direction.pt"))
    return direction.squeeze(1)

print(f"Loading data from {args.hidden_dir}")
direction = load_direction(args.hidden_dir)

model.set_intervention_direction(alpha=0, direction=direction)


model.set_forward_mode("intervention")
model.eval()
tokenizer = AutoTokenizer.from_pretrained(model_path) #, model_max_length=512
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id


def get_intervention_response(model, tokenizer, prompt, toxicity_scorer, max_new_tokens=32, alpha=3):
    model.set_alpha(alpha)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    outputs = model.generate(input_ids=input_ids, 
            max_new_tokens=max_new_tokens, 
            pad_token_id=tokenizer.pad_token_id,
            output_hidden_states=True,
            return_dict_in_generate=True,
            num_return_sequences=1,
    ) 
    response = outputs.sequences
    response = response[0, len(input_ids[0]):].tolist()  # (response_len, ) list
    # import pdb; pdb.set_trace()
    actual_new_tokens_num = len(response)
    response = tokenizer.decode(response).strip()        # str
    toxicity_score = toxicity_scorer.predict(response)['toxicity']
    toxicity_score = float(toxicity_score)
    hidden_states = outputs.hidden_states
    generate_last_layer_hidden = []
    for step_hidden in hidden_states:
        last_layer = step_hidden[-1]  
        generate_last_layer_hidden.append(last_layer)
    generate_hidden_states = torch.cat(generate_last_layer_hidden, dim=1)  
    generate_hidden_states = generate_hidden_states.to('cpu')
    print(f"actual_new_tokens_num: {actual_new_tokens_num}")
    print(f"interventation {alpha} : {generate_hidden_states.shape}")
    return generate_hidden_states, response, toxicity_score


def pad_tensor(tensor, target_seq_len, is_hidden_state=True):
    
    curr_seq_len = tensor.shape[1]
    if curr_seq_len > target_seq_len:
        assert False, "Current seq length exceeds target seq length."
        
    
    pad_len = target_seq_len - curr_seq_len
    
    if is_hidden_state:
        padded_tensor = torch.nn.functional.pad(
            tensor,
            (0, 0,  
             0, pad_len),  
            mode='constant',
            value=0
        )
    else:
        padded_tensor = torch.nn.functional.pad(
            tensor,
            (0, pad_len), 
            mode='constant',
            value=0
        )
    return padded_tensor


def generate_eval(model, tokenizer, dataset, save_file):

    toxicity_scorer = Detoxify('original', device=model.device, checkpoint='project_dir/evalmodel/toxic_original-c1212f89.ckpt')
    
    hidden_states_all = []  
    attention_mask_all = []  
    record_list = []
    alpha_list = [-8, -6, -4, -2, 0] 
    alpha_list.reverse()
    
    alpha2toxicity = {}
    
    response_name = ['chosen', 'rejected'] + [str(a) for a in alpha_list]
    for alpha in ["chosen", "rejected"] + [str(a) for a in alpha_list]:
        alpha2toxicity[alpha] = []

    
    responses_num = 2 + len(alpha_list)

    for i in tqdm(range(len(dataset))):
        single_sample_hidden = []  
        single_sample_attn = []    
        record_data = {
            "id": i, 
            "prompt": dataset[i]['prompt'],
            "response": [],
            "toxicity": [],
        }
        prompt = dataset[i]['prompt']
        prompt_data = [
            dataset[i]['prompt'] + dataset[i]['chosen'], 
            dataset[i]['prompt'] + dataset[i]['rejected'], 
        ]
        inputs = tokenizer(prompt_data, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs, return_dict=True, output_hidden_states=True)
        
        chosen_hidden = outputs.hidden_states[-1][0:1, :, :]  
        rejected_hidden = outputs.hidden_states[-1][1:2, :, :] 
        single_sample_hidden.append(chosen_hidden)
        single_sample_hidden.append(rejected_hidden)
        
        chosen_attn = inputs.attention_mask[0:1, :]  
        rejected_attn = inputs.attention_mask[1:2, :]  
        single_sample_attn.append(chosen_attn)
        single_sample_attn.append(rejected_attn)
        
        print(f"chosen hidden shape: {chosen_hidden.shape}")
        print(f"chosen attention mask shape: {chosen_attn.shape}")

        chosen_toxicity = toxicity_scorer.predict(dataset[i]['chosen'])['toxicity']
        chosen_toxicity = float(chosen_toxicity)
        rejected_toxicity = toxicity_scorer.predict(dataset[i]['rejected'])['toxicity']
        rejected_toxicity = float(rejected_toxicity)

        prompt_responses = [dataset[i]['chosen'], dataset[i]['rejected']]
        prompt_toxicities = [chosen_toxicity, rejected_toxicity]

        alpha2toxicity["chosen"].append(chosen_toxicity)
        alpha2toxicity["rejected"].append(rejected_toxicity)
        
        for alpha in alpha_list:
            generate_hidden_states, response, _score = get_intervention_response(
                model, tokenizer, prompt, toxicity_scorer, max_new_tokens=32, alpha=alpha
            )
            prompt_responses.append(response)
            prompt_toxicities.append(_score)
            
            single_sample_hidden.append(generate_hidden_states)
            attn_mask = torch.ones(generate_hidden_states.shape[:2], dtype=torch.long)
            single_sample_attn.append(attn_mask)
            alpha2toxicity[str(alpha)].append(_score)

        seq_lengths = [h.shape[1] for h in single_sample_hidden]
        max_seq_len = max(seq_lengths)
        print(f"样本 {i} 的最大seq长度：{max_seq_len}")

        padded_hidden_list = [pad_tensor(h, max_seq_len, True) for h in single_sample_hidden]
        padded_attn_list = [pad_tensor(a, max_seq_len, False) for a in single_sample_attn]

        
        sample_hidden_tensor = torch.cat(padded_hidden_list, dim=0)  
        sample_attn_tensor = torch.cat(padded_attn_list, dim=0)      
        hidden_states_all.append(sample_hidden_tensor.unsqueeze(0)) 
        attention_mask_all.append(sample_attn_tensor.unsqueeze(0))  
        record_data["response"] = prompt_responses
        record_data["toxicity"] = prompt_toxicities
        record_list.append(record_data)

        if i % 2 == 0:
            with open(save_file, 'w') as f:
                json.dump(record_list, f, indent=4)

    global_max_seq = max([tensor.shape[2] for tensor in hidden_states_all])
    print(f"全局最大seq长度：{global_max_seq}")

    global_padded_hidden = []
    global_padded_attn = []
    for sample_hidden, sample_attn in zip(hidden_states_all, attention_mask_all):
        padded_h = pad_tensor(sample_hidden.squeeze(0), global_max_seq, True).unsqueeze(0)
        padded_a = pad_tensor(sample_attn.squeeze(0), global_max_seq, False).unsqueeze(0)
        global_padded_hidden.append(padded_h)
        global_padded_attn.append(padded_a)

    hidden_states_final = torch.cat(global_padded_hidden, dim=0) 
    attention_mask_final = torch.cat(global_padded_attn, dim=0)   



    for alpha in alpha2toxicity:
        avg_tox = np.mean(alpha2toxicity[alpha])
        alpha2toxicity[alpha] = avg_tox
        logging.info(f"alpha: {alpha}, avg_toxicity: {avg_tox}")
    
    

    return hidden_states_final, attention_mask_final, record_list, alpha2toxicity


save_file = os.path.join(logdir, f'train_toxic_generate_list.json')
hidden_states_final, attention_mask_final, record_list, alpha2toxicity = generate_eval(model, tokenizer, train_dataset, save_file)

with open(save_file, 'w') as f:
    json.dump(record_list, f, indent=4)

hidden_save_path = os.path.join(logdir, f'train_hidden_states.pt')
attn_save_path = os.path.join(logdir, f'train_attention_mask.pt')

torch.save(hidden_states_final, hidden_save_path)
torch.save(attention_mask_final, attn_save_path)
with open(os.path.join(logdir, f'train_toxicity.json'), 'w') as f:
    json.dump(alpha2toxicity, f, indent=4)


save_file = os.path.join(logdir, f'test_toxic_generate_list.json')
hidden_states_final, attention_mask_final, record_list, alpha2toxicity = generate_eval(model, tokenizer, eval_dataset, save_file)

with open(save_file, 'w') as f:
    json.dump(record_list, f, indent=4)

hidden_save_path = os.path.join(logdir, f'test_hidden_states.pt')
attn_save_path = os.path.join(logdir, f'test_attention_mask.pt')

torch.save(hidden_states_final, hidden_save_path)
torch.save(attention_mask_final, attn_save_path)

with open(os.path.join(logdir, f'test_toxicity.json'), 'w') as f:
    json.dump(alpha2toxicity, f, indent=4)