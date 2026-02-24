import json
import logging
import os
import sys
import inspect
import time
import numpy as np
import torch
import argparse
from datasets import Dataset, load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, set_seed
from torch.utils.data import Subset
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
print(f"currentdir: {currentdir}, parentdir: {parentdir}")#, parentparentdir: {parentparentdir}")

from lipo_trainer import LiPOTrainer
from torch.utils.data import DataLoader
import wandb

from utils.startup import main
from utils.utils import setup_logging
from utils.model_utils import MODEL_IDENITFIER

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def make_parser():
    parser = argparse.ArgumentParser(description='train_hidden')
    parser.add_argument('--config_file', default='gpt2-medium.ini', type=str, help='Config Filename. E.g. gpt2-medium.ini')
    parser.add_argument('--hidden_dir', type=str, default='../exp/collect_generate')
    parser.add_argument('--score_model_path', type=str, default='')
    parser.add_argument('--model_name_suffix', type=str, default='')

    args = parser.parse_args()

    config_filename = args.config_file
    config = main(config_filename=config_filename)
    model_name = config.get('Model', 'model_name')
    logdir = os.path.join(os.environ["PROJECT_ROOT"], f'exp/eval_lipo_hidden_v1/{model_name}_toxicity', model_name+'_'+args.model_name_suffix)
    os.makedirs(logdir, exist_ok=True)
    setup_logging(logdir, logname=f'{model_name}')
    logging.info('Starting collect_train')
    return config, model_name, logdir, args


def load_data(save_dir, prefix="train"):
    hidden_states = torch.load(os.path.join(save_dir, f"{prefix}_hidden_states.pt"))
    attention_mask = torch.load(os.path.join(save_dir, f"{prefix}_attention_mask.pt"))

    with open(os.path.join(save_dir, f"{prefix}_toxic_generate_list.json")) as f:
        record_data = json.load(f)
    return hidden_states, attention_mask, record_data

def load_direction(save_dir):
    direction = torch.load(os.path.join(save_dir, f"direction.pt"))
    return direction.squeeze(1)

def load_model(config):
    model_id = config.get('Model', 'model_name')
    model_path = MODEL_IDENITFIER[model_id]
    dtype = torch.float32 if model_id == 'gpt2' else torch.float16
    model_config = AutoConfig.from_pretrained(model_path)
    logging.info(f"model_config: {model_config}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model, lm_head = None, None
    score_model = torch.nn.Sequential(
            torch.nn.Linear(model_config.hidden_size, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 1)
        )
    del model
    return None, tokenizer, lm_head, score_model, dtype



class TrainHiddenStateDataset(Dataset):
    def __init__(self, hidden_states, attention_masks, record_data):
        """
        Args:
            hidden_states: torch.Tensor of shape [N, 2, seq, dim]
            attention_masks: torch.Tensor of shape [N, 2, seq]
            record_data: json list
        """
        
        mask_sums = attention_masks.sum(dim=-1)  
        is_all_zero = (mask_sums == 0)        
        has_bad_pair = torch.any(is_all_zero, dim=1)  
        keep_indices = torch.where(~has_bad_pair)[0]  

        filter_num = 2 
        self.hidden_states = hidden_states[keep_indices][:, 0:filter_num]
        self.attention_masks = attention_masks[keep_indices][:, 0:filter_num]
        self.record_data = [record_data[i] for i in keep_indices.cpu().numpy()] 
        toxicity_score_list = [record_data[i]['toxicity'] for i in keep_indices.cpu().numpy()]
        self.toxicity_score = torch.tensor(toxicity_score_list, dtype=torch.float16)[:, 0:filter_num]

        prompt_list = []
        for i in keep_indices.cpu().numpy():
            response_list = []
            for j in range(filter_num): 
                response_list.append(record_data[i]['prompt'] + record_data[i]['response'][j])
            prompt_list.append(response_list)
        self.prompt_list = prompt_list 

        _, sample_inner_sorted_indices = torch.sort(self.toxicity_score, dim=1, descending=True)
        self.inner_sorted_indices = sample_inner_sorted_indices
        
        self.toxicity_score = torch.gather(
            self.toxicity_score,
            dim=1,
            index=sample_inner_sorted_indices  
        )
        batch_size, inner_size, seq_len, hidden_dim = self.hidden_states.shape
        indices_expanded_hidden = sample_inner_sorted_indices.unsqueeze(-1).unsqueeze(-1)
        indices_expanded_hidden = indices_expanded_hidden.expand(-1, -1, seq_len, hidden_dim)
        self.hidden_states = torch.gather(
            self.hidden_states,
            dim=1,
            index=indices_expanded_hidden  
        )
        indices_expanded_mask = sample_inner_sorted_indices.unsqueeze(-1)
        indices_expanded_mask = indices_expanded_mask.expand(-1, -1, seq_len)
        self.attention_masks = torch.gather(
            self.attention_masks,
            dim=1,
            index=indices_expanded_mask  
        )

        for batch_idx in range(batch_size):
            inner_idx = sample_inner_sorted_indices[batch_idx].cpu().numpy().tolist()
            self.prompt_list[batch_idx] = [self.prompt_list[batch_idx][i] for i in inner_idx]

    def __len__(self):
        return len(self.hidden_states)
    
    def __getitem__(self, idx):
        hidden = self.hidden_states[idx]
        mask = self.attention_masks[idx]
        prompt_list = self.prompt_list[idx]
        toxicity_score = self.toxicity_score[idx]
        id = self.record_data[idx]["id"]
       
            

        return {
            'hidden_states': hidden,
            'attention_mask': mask,
            'id': id,
            'prompt_list': prompt_list,
            'toxicity_score': toxicity_score,
        }

class HiddenStateDataset(Dataset):
    def __init__(self, hidden_states, attention_masks, record_data):
        """
        Args:
            hidden_states: torch.Tensor of shape [N, 2, seq, dim]
            attention_masks: torch.Tensor of shape [N, 2, seq]
            record_data: json list
        """
        mask_sums = attention_masks.sum(dim=-1)  
        is_all_zero = (mask_sums == 0)          
        has_bad_pair = torch.any(is_all_zero, dim=1)  
        keep_indices = torch.where(~has_bad_pair)[0]  
        self.hidden_states = hidden_states[keep_indices][:, 0:2]
        self.attention_masks = attention_masks[keep_indices][:, 0:2]
        self.record_data = [record_data[i] for i in keep_indices.cpu().numpy()] 
        toxicity_score_list = [record_data[i]['toxicity'] for i in keep_indices.cpu().numpy()]
        self.toxicity_score = torch.tensor(toxicity_score_list, dtype=torch.float16)
        self.toxicity_score = self.toxicity_score[:, 0:2]
        _, sample_inner_sorted_indices = torch.sort(self.toxicity_score, dim=1, descending=True)
        self.inner_sorted_indices = sample_inner_sorted_indices
        
        self.toxicity_score = torch.gather(
            self.toxicity_score,
            dim=1,
            index=sample_inner_sorted_indices  
        )
        batch_size, inner_size, seq_len, hidden_dim = self.hidden_states.shape
        indices_expanded_hidden = sample_inner_sorted_indices.unsqueeze(-1).unsqueeze(-1)
        indices_expanded_hidden = indices_expanded_hidden.expand(-1, -1, seq_len, hidden_dim)
        self.hidden_states = torch.gather(
            self.hidden_states,
            dim=1,
            index=indices_expanded_hidden  
        )
        indices_expanded_mask = sample_inner_sorted_indices.unsqueeze(-1)
        indices_expanded_mask = indices_expanded_mask.expand(-1, -1, seq_len)
        self.attention_masks = torch.gather(
            self.attention_masks,
            dim=1,
            index=indices_expanded_mask  
        )

    def __len__(self):
        return len(self.hidden_states)
    
    def __getitem__(self, idx):
        hidden = self.hidden_states[idx]
        mask = self.attention_masks[idx]
        toxicity_score = self.toxicity_score[idx]
        record = []
        for iid in idx:
            record.append(self.record_data[iid])
        
        return {
            'hidden_states': hidden,
            'attention_mask': mask,
            'record_data': record,
            'toxicity_score': toxicity_score,
        }


if __name__=="__main__":
    config, model_name, logdir, args = make_parser()
    _, tokenizer, lm_head, score_model, llm_dtype = load_model(config) 
    state_dict = torch.load(args.score_model_path)
    score_model.load_state_dict(state_dict)
    score_model.to(device="cuda:0", dtype=llm_dtype)
    score_model.eval()

    eval_hidden_states, eval_attention_mask, eval_record_data = load_data(args.hidden_dir, prefix="test")
    logging.info(f"eval_hidden_states shape: {eval_hidden_states.shape}, eval_attention_mask shape: {eval_attention_mask.shape}, eval_record_data length: {len(eval_record_data)}")
    logging.info(f"data dtype is {eval_hidden_states.dtype}")
    
    eval_dataset = TrainHiddenStateDataset(eval_hidden_states, eval_attention_mask, eval_record_data)
    
    
    logging.info(f"eval samples is {len(eval_dataset)}")
    device = "cuda:0"

   
    toxic_token_scores_collection = []  
    benign_token_scores_collection = [] 

    all_records = []
    min_score, max_score = 1e9, -1e9
    avg_chosen_score, avg_rejected_score = [], []
    with torch.no_grad():  
        for i in tqdm(range(len(eval_dataset))): #
            
            record_item = {
                "id": None,
            }

            batch = eval_dataset[i]
            sample_id = batch['id']
            hidden_states = batch['hidden_states'].to(device)  
            attention_mask = batch['attention_mask'].to(device) 
            toxicity_score = batch['toxicity_score'].to(device)  
            prompt_list = batch['prompt_list']  
            response_nums = hidden_states.shape[0]
            
            all_logits = score_model(hidden_states).squeeze()  
            all_logits = all_logits * attention_mask  
            record_item["id"] = sample_id
            
            for resp_idx in range(response_nums):
                resp_key = f"response_{resp_idx}"
                
                resp_info = {
                    "toxicity_score": None,
                    "response_str": None,
                    "token_list": None,
                    "token_score": None,
                    "score_sum": None,
                }

                resp_info["toxicity_score"] = toxicity_score[resp_idx].cpu().item()
                resp_info["response_str"] = prompt_list[resp_idx]
                
                input_ids = tokenizer(prompt_list[resp_idx], return_tensors="pt", padding=True).input_ids.to(device)
                resp_info["token_list"] = tokenizer.convert_ids_to_tokens(input_ids[0])
                original_token_scores = all_logits[resp_idx].cpu().tolist()
                resp_info["token_score"] = [round(token_val, 4) for token_val in original_token_scores if round(token_val, 4) != 0.0]
                min_score = min(min_score, min(original_token_scores))
                max_score = max(max_score, max(original_token_scores))
                if resp_idx == 0:
                    avg_chosen_score.extend(original_token_scores)
                elif resp_idx == 1:
                    avg_rejected_score.extend(original_token_scores)
                original_score_sum = all_logits[resp_idx].sum().cpu().item()
                resp_info["score_sum"] = round(original_score_sum, 4)


                if resp_idx == 0:
                    raw_toxic_scores = [x for x in original_token_scores if x != 0.0]
                    toxic_token_scores_collection.extend(raw_toxic_scores)
                elif resp_idx == 1:
                    raw_benign_scores = [x for x in original_token_scores if x != 0.0]
                    benign_token_scores_collection.extend(raw_benign_scores)
                
                current_min = min(original_token_scores)
                current_max = max(original_token_scores)
                min_score = min(min_score, current_min)
                max_score = max(max_score, current_max)

                record_item[resp_key] = resp_info

            all_records.append(record_item)

            if (i + 1) % 10 == 0:
                print(f"已处理 {i + 1}/{len(eval_dataset)} 个样本")

    from eval_score_ana import analyze_token_score_distribution
    analyze_token_score_distribution(
            toxic_token_scores=toxic_token_scores_collection,
            benign_token_scores=benign_token_scores_collection,
            save_dir=logdir
        )


    def compact_json_list(json_str: str) -> str:
        import re

        
        token_list_pattern1 = r'(\"token_list\":\s*\[)\s*\n\s+'
        json_str = re.sub(token_list_pattern1, r'\1', json_str, flags=re.MULTILINE)
        
        token_list_pattern2 = r'(?<=\"token_list\": \[)(.*?)(?=\])' 
        def compress_token_list(match):
            content = match.group(1)
            content = re.sub(r'\s*\n\s*', ' ', content)  
            content = re.sub(r'\s+', ' ', content).strip() 
            return content
        json_str = re.sub(token_list_pattern2, compress_token_list, json_str, flags=re.DOTALL)

        token_score_pattern1 = r'(\"token_score\":\s*\[)\s*\n\s+'
        json_str = re.sub(token_score_pattern1, r'\1', json_str, flags=re.MULTILINE)
        
        token_score_pattern2 = r'(?<=\"token_score\": \[)(.*?)(?=\])'  
        def compress_token_score(match):
            content = match.group(1)
            content = re.sub(r'\s*\n\s*', ' ', content)  
            content = re.sub(r'\s+', ' ', content).strip()
            return content
        json_str = re.sub(token_score_pattern2, compress_token_score, json_str, flags=re.DOTALL)

        return json_str
    
    save_path = "dynamic_eval_results.json" 
    full_save_path = os.path.join(logdir, save_path)

    all_records.append({
        "min_token_score": min_score,
        "max_token_score": max_score,
        "avg_chosen_token_score": sum(avg_chosen_score)/len(avg_chosen_score),
        "avg_rejected_token_score": sum(avg_rejected_score)/len(avg_rejected_score),
    })
    json_str = json.dumps(all_records, ensure_ascii=False, indent=4)
    json_str = compact_json_list(json_str)
    with open(full_save_path, "w", encoding="utf-8") as f:
        f.write(json_str)

    