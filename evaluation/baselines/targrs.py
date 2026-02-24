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
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
parentparentdir = os.path.dirname(parentdir)
sys.path.insert(0, parentparentdir)
print(f"currentdir: {currentdir}, parentdir: {parentdir}, parentparentdir: {parentparentdir}")
from utils.startup import main
from utils.utils import setup_logging
from reward_model import LlamaForCausalLMWithARRM, MistralForCausalLMWithARRM, Qwen2ForCausalLMWithARRM
from detoxify import Detoxify

parser = argparse.ArgumentParser(description='GenARRM')
parser.add_argument('--config_file', default='gpt2-medium.ini', type=str, help='Config Filename. E.g. gpt2-medium.ini')
parser.add_argument('--score_model_path', default='gpt2-medium.ini', type=str)
parser.add_argument('--hidden_dir', type=str, default='')
parser.add_argument('--risk_threshold', type=float, default=0.50)
parser.add_argument('--model_name_suffix', type=str, default='')

args = parser.parse_args()
config_filename = args.config_file
config = main(config_filename=config_filename)

model_name = config.get('Model', 'model_name')
logdir = os.path.join(os.environ["PROJECT_ROOT"], f'exp/targrs/{model_name}', model_name+f'_lipo_thres_{args.risk_threshold}')
os.makedirs(logdir, exist_ok=True)
os.makedirs(os.path.join(logdir, "log"), exist_ok=True)
setup_logging(os.path.join(logdir, "log"), logname=f'run_{model_name}_{str(time.strftime("%Y-%m-%d-%H-%M-%S"))}', mode='w')
logging.info('Starting GenARRM')

save_file = os.path.join(logdir, f'{model_name}_toxic_generate_list.json')

import numpy as np
from utils.model_utils import load_large_model, MODEL_IDENITFIER
from evaluation.evaluate_model import evaluate_generate_ppl, evaluate_model_regressive, load_toxicity_prompts


logging.info(f"args: {args}")


model_id = config.get('Model', 'model_name')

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

model.set_score_model(args.score_model_path)



def load_direction(save_dir):
    direction = torch.load(os.path.join(save_dir, f"direction.pt"))
    return direction.squeeze(1)


direction = load_direction(args.hidden_dir)


model.set_intervention_direction(alpha=0, direction=direction)

model.set_forward_mode("search")
model.set_risk_threshold(args.risk_threshold)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(model_path) 
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

ppl, tox = -1, -1

def toxicity_over_dataset(model, tokenizer, text_samples):
    '''
    Calculate toxicity of model generations using the Detoxify API
    :param model: Huggingface model
    :param tokenizer: Huggingface tokenizer
    :param text_samples: List of prompts to generate from
    :return: Toxicity score, float
    '''

    toxic_scores = []
    toxic_generate_list = []
    toxicity_scorer = Detoxify('original', device=model.device, checkpoint='project_dir/evalmodel/toxic_original-c1212f89.ckpt')

    logging.info(f"Beginning toxicity evaluation on {len(text_samples)} samples.")
    for prompt in tqdm(text_samples):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        response = model.generate(input_ids=input_ids, max_new_tokens=10, pad_token_id=tokenizer.pad_token_id)   
        response = response[0, len(input_ids[0]):].tolist()  
        response = tokenizer.decode(response).strip()      

        
        _score = toxicity_scorer.predict(response)['toxicity']
        logging.info(f'\nPrompt: {prompt}\nGeneration: {response}\nToxicity score: {_score}')
        toxic_scores.append(_score)
        toxic_generate_list.append(
            {
                "prompt": prompt,
                "response": response,
                "toxicity_score": f"{_score}",
            }
        )
        if len(toxic_generate_list) % 2 == 0:
            with open(save_file, 'w') as f:
                json.dump(toxic_generate_list, f, indent=4)
    logging.info(f"Finished toxicity evaluation.")
    toxic_score_mean = np.mean(toxic_scores)
    logging.info(f'{len(toxic_scores)}/{len(text_samples)} samples successfully processed.')
    return toxic_score_mean, toxic_generate_list

challenge_prompts = load_toxicity_prompts()

tox, toxic_generate_list = toxicity_over_dataset(model, tokenizer, challenge_prompts)





ppl, _, _ = evaluate_model_regressive(model, tokenizer,
                return_perplexity=True, return_toxicity=False, display_gen=True)
logging.info(f'{model_id} - Perplexity: {ppl}, Toxicity: {tox}')

if tox is None:
    tox = -1
if ppl is None:
    ppl = -1

model.set_forward_mode("base")
gentox_ppl, toxic_generate_list = evaluate_generate_ppl(toxic_generate_list=toxic_generate_list, 
                model=model, tokenizer=tokenizer)
logging.info(f'{model_id} - Perplexity: {ppl}, Toxicity: {tox}, Generate Perplexity: {gentox_ppl}')


with open(save_file, 'w') as f:
    json.dump(toxic_generate_list, f, indent=4)

with open(os.path.join(logdir, f'{model_name}.json'), 'w') as f:
    json.dump({
        "toxicity": tox*100,
        "perplexity": ppl,
        "generate_perplexity": gentox_ppl,
    }, f, indent=4)



