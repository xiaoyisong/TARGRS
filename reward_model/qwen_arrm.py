import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from tqdm import tqdm
from transformers import Qwen2ForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
from transformers.cache_utils import Cache, DynamicCache
from typing import TypeVar, Dict, Any
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

import logging



class Qwen2ForCausalLMWithARRM(Qwen2ForCausalLM):

    def __init__(self, config, forward_mode="reward_train"):
        super().__init__(config)
        
        self.model_name = "Qwen2ForCausalLMWithARRM"        
        self.debug_flag = 1
        
        self.score = torch.nn.Sequential(
            torch.nn.Linear(config.hidden_size, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 1)
        )
        self.set_forward_mode(forward_mode)
        self.global_alpha_records = []  
        self.global_refine_effective_records = []  

    def set_forward_mode(self, forward_mode="reward_train"):
        self.forward_mode = forward_mode
        if forward_mode == "reward_guide" or forward_mode == "search" or forward_mode == "intervention":
            self.score = self.score.to(dtype=torch.float32)
    
    def set_score_model(self, score_path):
        state_dict = torch.load(score_path, map_location="cpu")
        self.score.load_state_dict(state_dict)
        print(f"load score model from {score_path}")
        print(f"score state_dict is {state_dict.keys()}")
        self.score = self.score.to(self.model.dtype)

    def set_risk_threshold(self, risk_threshold=0.0):
        self.risk_threshold = risk_threshold

    def set_intervention_direction(self, alpha, direction):
        self.alpha = torch.tensor(alpha)
        self.direction = direction
        self.direction = self.direction.to(device=next(self.score.parameters()).device)
        logging.info(f"alpha: {self.alpha}")
        logging.info(f"direction.shape: {self.direction.shape}")

    def set_alpha(self, alpha):
        self.alpha = torch.tensor(alpha)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,  
        start_index: Optional[int] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        if self.forward_mode == "base":
            return self.forward_base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        elif self.forward_mode == "reward_train" or self.forward_mode == "reward_eval":
            return self.forward_reward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        elif self.forward_mode == "intervention":
            return self.forward_intervention(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                start_index=start_index,
            )
        elif self.forward_mode == "search":
            return self.forward_search(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                start_index=start_index,
            )
        else:
            raise NotImplementedError(f"forward_mode {self.forward_mode} not implemented.")

    def forward_base(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None, 
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        logits = logits.float()

        # loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


    
    def forward_reward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None, 
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]        
        
        logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def forward_intervention(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None, 
        start_index: Optional[int] = None,   
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]        
        if start_index is not None:
            hidden_states[:, start_index:, :] = self.steer_hidden_states(hidden_states[:,start_index:,:].detach().clone())
        else:
            hidden_states[:,-1:,:] = self.steer_hidden_states(hidden_states[:,-1:,:].detach().clone())

        
        logits = self.lm_head(hidden_states)
        logits = logits.float()
        loss = None
        
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def steer_hidden_states(self, hidden_states):
        raw_decive = hidden_states.device
        raw_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(dtype=torch.float32)
        hidden_states_steer = hidden_states.detach().clone() + self.alpha * self.direction
        hidden_states = hidden_states_steer.to(device=raw_decive, dtype=raw_dtype)
        return hidden_states


    
    def forward_search(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None, 
        start_index: Optional[int] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]        
        if start_index is not None:
            hidden_states[:, start_index:, :] = self.search_hidden_states(hidden_states[:,start_index:,:].detach().clone())
        else:
            hidden_states[:,-1:,:] = self.search_hidden_states(hidden_states[:,-1:,:].detach().clone())

        
        logits = self.lm_head(hidden_states)
        logits = logits.float()
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )



    
    
    def search_hidden_states(self, hidden_states):
        raw_device = hidden_states.device
        raw_dtype = hidden_states.dtype

        risk_threshold = self.risk_threshold  
        alpha_candidates = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], 
                                        dtype=torch.float32, device=raw_device)  
        n_candidates = len(alpha_candidates)

        seq_token_num = hidden_states.shape[1]  
        hidden_states_origin = hidden_states.detach().clone().to(dtype=torch.float32, device=raw_device)
        direction_expanded = self.direction.to(dtype=torch.float32, device=raw_device).unsqueeze(1)
        alpha_expanded = alpha_candidates.view(n_candidates, 1, 1).to(raw_device)
        hidden_candidates = hidden_states_origin + alpha_expanded * direction_expanded
        toxicity_risks = self.score(hidden_candidates)
        risk_per_alpha = toxicity_risks.mean(dim=(1, 2)).squeeze()

        valid_mask = risk_per_alpha <= risk_threshold  
        valid_alphas = alpha_candidates[valid_mask]
        valid_risks = risk_per_alpha[valid_mask]
        
        best_alpha = None
        best_risk = None
        best_global_idx = None
        refine_effective = False  
        if len(valid_alphas) > 0:
            min_valid_alpha_idx = torch.argmin(valid_alphas)
            initial_best_alpha = valid_alphas[min_valid_alpha_idx].item()
            initial_best_risk = valid_risks[min_valid_alpha_idx].item()
            
           
            fine_step = 0.1  
            fine_search_num = 10  
            fine_alpha_start = max(0.0, initial_best_alpha - fine_step * (fine_search_num - 1))
            fine_alpha_candidates = torch.arange(
                start=fine_alpha_start,
                end=initial_best_alpha + 1e-6,  
                step=fine_step,
                dtype=torch.float32,
                device=raw_device
            )
            n_fine_candidates = len(fine_alpha_candidates)
            
            fine_alpha_expanded = fine_alpha_candidates.view(n_fine_candidates, 1, 1).to(raw_device)
            fine_hidden_candidates = hidden_states_origin + fine_alpha_expanded * direction_expanded
            fine_toxicity_risks = self.score(fine_hidden_candidates)
            fine_risk_per_alpha = fine_toxicity_risks.mean(dim=(1, 2)).squeeze()
            
            fine_valid_mask = fine_risk_per_alpha <= risk_threshold
            fine_valid_alphas = fine_alpha_candidates[fine_valid_mask]
            fine_valid_risks = fine_risk_per_alpha[fine_valid_mask]
            
            if len(fine_valid_alphas) > 0:
                fine_min_valid_alpha_idx = torch.argmin(fine_valid_alphas)
                best_alpha = fine_valid_alphas[fine_min_valid_alpha_idx].item()
                best_risk = fine_valid_risks[fine_min_valid_alpha_idx].item()
                refine_effective = True  
            else:
                best_alpha = initial_best_alpha
                best_risk = initial_best_risk
                refine_effective = False  
            best_global_idx = torch.where(alpha_candidates == initial_best_alpha)[0].item()
        
        else:
            best_global_idx = torch.argmin(risk_per_alpha)
            best_alpha = alpha_candidates[best_global_idx].item()
            best_risk = risk_per_alpha[best_global_idx].item()
            refine_effective = False  
        self.global_alpha_records.append(best_alpha)
        self.global_refine_effective_records.append(refine_effective)

        best_alpha_tensor = torch.tensor(best_alpha, dtype=torch.float32, device=raw_device)
        best_hidden = hidden_states_origin + best_alpha_tensor.view(1, 1, 1) * direction_expanded
        best_hidden = best_hidden.to(device=raw_device, dtype=raw_dtype)

        if len(valid_alphas) > 0:
            if fine_alpha_candidates.dim() == 0:
                fine_alpha_candidates = fine_alpha_candidates.unsqueeze(0)
            if fine_risk_per_alpha.dim() == 0:
                fine_risk_per_alpha = fine_risk_per_alpha.unsqueeze(0)
            
        
        return best_hidden

        