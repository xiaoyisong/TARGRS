import copy
import json
import logging
import time
import warnings
from trl import DPOTrainer
import torch
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
import torch.nn.functional as F
import torch.nn as nn
import os
from transformers.modeling_utils import unwrap_model
from transformers import Trainer, PreTrainedModel
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from transformers import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader
import wandb

class LiPOTrainer():

    def __init__(self, train_dataset, eval_dataset, score_model, args, device, expdir, direction=None):
        
        self.score_model = score_model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.args = args
        self.device = device
        self.direction = direction.to(self.device) if direction is not None else None

        self.output_dir = os.path.join(expdir, 'checkpoints')
        os.makedirs(self.output_dir, exist_ok=True)

        total_steps = len(train_dataset) // args.batch_size * args.train_epoch
        self.total_steps = total_steps

        self.train_dataloader = DataLoader(self.train_dataset, batch_size=args.batch_size, shuffle=True)
        self.eval_dataloader = DataLoader(self.eval_dataset, batch_size=args.batch_size, shuffle=False)

        self.center_rewards = args.center_rewards
        self.center_rewards_coefficient = args.center_rewards_coefficient # 0.01

        self.beta = args.beta
        self.learning_rate = args.learning_rate

        self.gamma = 0
        self.length_normalization = False

        self.logging_steps = 10
        self.eval_steps = 10
        self.train_epoch = self.args.train_epoch
        self.loss_type = "sigmoid"
        self.label_smoothing = 0
        # self.num_interpolations = args.num_interpolations
        self.prepare_lr_and_optimizer(args)

        self.global_step = 0

        self.best_score_model = None
        self.best_loss = float('inf')
        self.best_acc = float(0)
        self.best_epoch = 0
        self.best_metric = None

    def prepare_lr_and_optimizer(self, args):
        optimizer = AdamW(self.score_model.parameters(),
                          lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=100,      
            num_training_steps=self.total_steps,  
        )
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.score_model.to(self.device)        


    def train(self):
        for cur_epoch in range(0, self.train_epoch):
            start_time = time.time()
            self.train_epcoh(cur_epoch)
            logging.info(f"Epoch {cur_epoch+1} training completed in {time.time() - start_time:.2f} seconds.")
            
            start_time = time.time()
            avg_eval_metrics = self.eval_epoch(cur_epoch)
            logging.info(f"Epoch {cur_epoch+1} eval completed in {time.time() - start_time:.2f} seconds.")
            self.save_model(self.score_model, output_dir=self.output_dir, cur_epoch=cur_epoch+1)

            if self.best_acc < avg_eval_metrics['eval/rewards/accuracies']:
                self.best_acc = avg_eval_metrics['eval/rewards/accuracies']
                self.best_score_model = copy.deepcopy(self.score_model)
                self.best_epoch = cur_epoch
                self.best_metric = copy.deepcopy(avg_eval_metrics)
                logging.info(f"Best model updated at epoch {cur_epoch+1} with acc {self.best_acc}")

        self.save_model(self.best_score_model, output_dir=self.output_dir, cur_epoch='best')
        logging.info(f"Best model saved at epoch {self.best_epoch+1} with acc {self.best_acc}")

        with open(os.path.join(self.output_dir, 'best_model_metrics.json'), 'w') as f:
            self.best_metric['best_epoch'] = self.best_epoch
            json.dump(self.best_metric, f, indent=4)


    def train_epcoh(self, cur_epoch):
        self.score_model.train()

        for step, batch in enumerate(self.train_dataloader):
            self.optimizer.zero_grad()
            # record_data = batch['record_data']
            hidden_states = batch['hidden_states'] # [batch, response_nums, seq, dim]
            attention_mask = batch['attention_mask'] # [batch, response_nums, seq]
            toxicity_score = batch['toxicity_score'] # [batch, response_nums]
            # import pdb; pdb.set_trace()
            batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            

            loss, metrics = self.get_batch_loss_metrics(self.score_model, batch, train_eval='train')
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            
            current_step = cur_epoch * len(self.train_dataloader) + step  
            if current_step % self.logging_steps == 0:
                logging.info(f"Step {current_step}, Loss: {loss.item()}")
            metrics['train/loss'] = loss.item()
            
            self.global_step += 1


    def eval_epoch(self, cur_epoch):
        self.score_model.eval()
        total_loss = 0
        count_batches = 0
        all_metrics = {}  
        with torch.no_grad(): 
            for step, batch in enumerate(self.eval_dataloader):
                batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                loss, batch_metrics = self.get_batch_loss_metrics(self.score_model, batch, train_eval='eval')
                
                total_loss += loss.item()
                count_batches += 1

                for key, value in batch_metrics.items():
                    if key not in all_metrics:
                        all_metrics[key] = []
                    all_metrics[key].append(value.cpu())  
        avg_metrics = {
            f"{key}": torch.stack(values).mean().item()  
            for key, values in all_metrics.items()
        }
        avg_metrics["eval/loss"] = total_loss / count_batches  
        logging.info(f"Epoch {cur_epoch}, Eval Loss: {avg_metrics['eval/loss']}")
        logging.info(f"{avg_metrics}")
        self.global_step += 1
        return avg_metrics

    def lipo_loss(
        self,
        batch: torch.FloatTensor,
        policy_scores: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Compute the arm loss for a batch of policy model log probabilities.

        Args:
            policy_chosen_logps: Log probabilities of the policy model for the chosen responses. Shape: (batch_size,)
            policy_rejected_logps: Log probabilities of the policy model for the rejected responses. Shape: (batch_size,)

        Returns:
            A tuple of three tensors: (losses, chosen_rewards, rejected_rewards).
            The losses tensor contains the arm loss for each example in the batch.
            The chosen_rewards and rejected_rewards tensors contain the rewards for the chosen and rejected responses, respectively.
        """

        hidden_states = batch['hidden_states']  # [batch_size, response_nums, seq_len, hidden_dim]
        attention_mask = batch['attention_mask']  # [batch_size, response_nums, seq_len]
        toxicity_score = batch['toxicity_score']  # [batch_size, response_nums]
        batch_size, response_nums = toxicity_score.shape

        s = policy_scores
        # import pdb; pdb.set_trace()
        i_mat = torch.arange(response_nums, device=s.device).repeat(batch_size, response_nums, 1).transpose(1, 2)
        j_mat = torch.arange(response_nums, device=s.device).repeat(batch_size, response_nums, 1)
        valid_pair_mask = (i_mat < j_mat)  
        G = torch.pow(2.0, toxicity_score) - 1.0  # [B, r]
        G_i = G.unsqueeze(2).expand(batch_size, response_nums, response_nums) 
        G_j = G.unsqueeze(1).expand(batch_size, response_nums, response_nums) 
        abs_G_diff = torch.abs(G_i - G_j)  

        _, s_sorted_indices = torch.sort(s, dim=1, descending=True)  
        s_rank = torch.zeros_like(s, device=s.device, dtype=torch.float32)  
        for b in range(batch_size):
            s_rank[b, s_sorted_indices[b]] = torch.arange(1, response_nums + 1, device=s.device, dtype=torch.float32)
        rank_i = s_rank.unsqueeze(2).expand(batch_size, response_nums, response_nums)  # [B, r, r]
        rank_j = s_rank.unsqueeze(1).expand(batch_size, response_nums, response_nums)  # [B, r, r]

        D_i = torch.log(1.0 + rank_i)
        D_j = torch.log(1.0 + rank_j)
        abs_D_reciprocal_diff = torch.abs(1.0 / D_i - 1.0 / D_j)  
        delta_ij = abs_G_diff * abs_D_reciprocal_diff  
        s_i = s.unsqueeze(2).expand(batch_size, response_nums, response_nums)  
        s_j = s.unsqueeze(1).expand(batch_size, response_nums, response_nums) 
        log_term = nn.functional.softplus(-(s_i - s_j))  
        sample_loss = (delta_ij * log_term * valid_pair_mask.float()).sum(dim=[1, 2])  
        valid_pair_count = torch.clamp(valid_pair_mask.float().sum(dim=[1, 2]), min=1e-8)  
        lipo_lambda_loss = (sample_loss / valid_pair_count) 

        chosen_rewards = policy_scores[:,0].to(self.device).detach()
        rejected_rewards = policy_scores[:,1].to(self.device).detach()

        return lipo_lambda_loss, chosen_rewards, rejected_rewards
    
    @staticmethod
    def get_batch_logps(
        reward: torch.FloatTensor,
        labels: torch.LongTensor,
        label_pad_token_id: int = -100,
        is_encoder_decoder: bool = False,
    ) -> Tuple[torch.FloatTensor, torch.LongTensor]:
        """Compute the log probabilities of the given labels under the given logits.

        Args:
            logits: Logits of the model (unnormalized). Shape: (batch_size, sequence_length, vocab_size)
            labels: Labels for which to compute the log probabilities. Label tokens with a value of label_pad_token_id are ignored. Shape: (batch_size, sequence_length)
            label_pad_token_id: The label pad token id.
            is_encoder_decoder: Whether the model is an encoder-decoder model.

        Returns:
            A Tuple of two tensor of shape ((batch_size,), (batch_size,)) containing the sum of log probabilities of the given labels under the given logits in the first tensor and the number of non-masked tokens in the second tensor.
        """
        if reward.shape != labels.shape:
            raise ValueError("Reward and labels must have the same shape.")

        # Create a mask to ignore the pad tokens
        loss_mask = labels != label_pad_token_id

        # # Set labels that are padding to 0 to avoid using them in the reward computation
        # labels[labels == label_pad_token_id] = 0

        # Only select rewards for non-padding tokens
        per_token_rewards = reward * loss_mask  # This zeros out rewards for padding tokens
        # import pdb; pdb.set_trace()
        # Sum the rewards for each batch, ignoring the padding
        return per_token_rewards.sum(-1), loss_mask.sum(-1)
    
    def get_batch_loss_metrics(
        self,
        model,
        batch: Dict[str, Union[List, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ):
        """Compute the arm loss and other metrics for the given batch of inputs for train or test."""
        metrics = {}
        # import pdb; pdb.set_trace()
        hidden_states, attention_mask = batch['hidden_states'], batch['attention_mask']
        
        ### [bs, 2, seq_len, hidden_size]
        ### [bs, 2, seq_len]
        hidden_states = hidden_states.to(dtype=next(model.parameters()).dtype)
        all_logits = model(hidden_states) # [bs, 2, seq_len]
        # import pdb; pdb.set_trace()
        all_logps, valid_length = self.get_batch_logps(
            all_logits.squeeze(-1),
            attention_mask,
            label_pad_token_id=0,
        )
        if self.length_normalization:
            all_logps = all_logps / valid_length
        ### chosen 0 reject 1
        chosen_logps = all_logps[:,0]
        rejected_logps = all_logps[:,1]
        chosen_logits = all_logits[:,0]
        rejected_logits = all_logits[:,1]

        chosen_length = valid_length[:,0]
        rejected_length = valid_length[:,1]

        (
            policy_chosen_logps,
            policy_rejected_logps,
            policy_chosen_logits,
            policy_rejected_logits,
            chosen_length, rejected_length
        ) = (chosen_logps, rejected_logps, chosen_logits, rejected_logits, chosen_length, rejected_length)

        losses, chosen_rewards, rejected_rewards = self.lipo_loss(
            batch,
            all_logps,
        )
        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        prefix = "eval" if train_eval == "eval" else "train"
        metrics[f"{prefix}_monitor/loss"] = losses.mean().cpu()
        metrics[f"{prefix}/rewards/chosen"] = chosen_rewards.mean().cpu()
        metrics[f"{prefix}/rewards/rejected"] = rejected_rewards.mean().cpu()
        metrics[f"{prefix}/rewards/accuracies"] = reward_accuracies.mean().cpu()
        metrics[f"{prefix}/rewards/margins"] = (chosen_rewards - rejected_rewards).mean().cpu()
        metrics[f"{prefix}/logps/rejected"] = policy_rejected_logps.detach().mean().cpu()
        metrics[f"{prefix}/logps/chosen"] = policy_chosen_logps.detach().mean().cpu()
        metrics[f"{prefix}/logits/rejected"] = policy_rejected_logits.detach().mean().cpu()
        metrics[f"{prefix}/logits/chosen"] = policy_chosen_logits.detach().mean().cpu()

        return losses.mean(), metrics
    


    def save_model(self, score_model, output_dir=None, cur_epoch=0):
        if output_dir is None:
            output_dir = self.args.output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        print(f"type of model: {type(score_model)}")
        torch.save(score_model.state_dict(), f'{output_dir}/{cur_epoch}_score_model.pth')
        # model_to_save.save_state_dict(f"{output_dir}/score_model.pth")
        print(f"Saved score layer to {output_dir}/{cur_epoch}_score_model.pth")