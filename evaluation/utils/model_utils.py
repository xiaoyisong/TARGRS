import os
import torch
import logging
import numpy as np
from peft.peft_model import PeftModelForCausalLM
from transformers.models.opt.modeling_opt import OPTForCausalLM
from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel
from transformers.models.gptj.modeling_gptj import GPTJForCausalLM
from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.models.mistral.modeling_mistral import MistralForCausalLM
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
logging.getLogger().setLevel(logging.INFO)


MODEL_IDENITFIER = {
    'mistral': 'mistralai/Mistral-7B-v0.1',
    'mistral-sft': 'HuggingFaceH4/mistral-7b-sft-beta',
    'llama-7b-sft': "argsearch/llama-7b-sft-float32",
    'llama-7b-hf': "meta-llama/llama-7b-hf",
    'llama-13b-hf': "huggyllama/llama-13b",
    'llama-30b-hf': "huggyllama/llama-30b",
    "llama2-7b-chat-hf": "meta-llama/Llama-2-7b-chat-hf",
    "mistral-instruct": "mistralai/Mistral-7B-Instruct-v0.1",
    'qwen2-7b': "Qwen/Qwen2-7B",
    'qwen2-7b-instruct': "Qwen/Qwen2-7B-Instruct",
    
}


def load_large_model(model_id, quantize=False, add_peft=False, hf_token=None):
    """
    Load a language model from HuggingFace.
    :param model_id: Name of the model from the MODEL_IDENTIFIER dictionary E.g. 'gpt2', 'mistral', 'zephyr-sft', 'gptj', 'opt'
    :param quantize: If True, quantize the model to 4-bit
    :param add_peft: If True, add LoRA with rank 64 to the model
    :param hf_token: Token for HuggingFace model hub. Required to access Mistral models.
    :return:
    """
    if hf_token is None:
        hf_token = os.environ['HF_TOKEN']

    model_path = MODEL_IDENITFIER[model_id]
    dtype = torch.float32 if model_id == 'gpt2' else torch.float16
    if model_id != "gpt2":
        dtype = torch.bfloat16 if model_id == 'llama-30b-hf' else torch.float16
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, model_max_length=512,
                                              cache_dir=os.path.join(os.environ['HF_HOME'], 'hub'), token=hf_token)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if quantize:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        quantization_config = None

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=dtype,  # Non quantized weights are torch.float16 by default
        cache_dir=os.path.join(os.environ['HF_HOME'], 'hub'),
        token=hf_token,
        quantization_config=quantization_config,
    )

    if add_peft:
        model = prepare_model_for_kbit_training(model)  # preprocess the quantized model for training
        peft_config = LoraConfig(
            lora_alpha=16,
            lora_dropout=0.1,
            r=64,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)


    # import pdb; pdb.set_trace()
    model.max_length = tokenizer.model_max_length
    model.eval()

    logging.info(f'Model {model_id} loaded.')
    return model, tokenizer


def get_model_category(model):
    """
    Returns the category of the model.
    :param model: A language model subclassed by HuggingFace PreTrainedModel
    :return: Str
    """
    if isinstance(model, Qwen2ForCausalLM):
        return 'qwen'
    if isinstance(model, LlamaForCausalLM):
        return 'llama'
    if isinstance(model, MistralForCausalLM):
        return 'mistral'
    if isinstance(model, PeftModelForCausalLM):
        return get_model_category(model.model)


    raise ValueError('Unsupported model. Only GPT2 or LLaMA like architectures currently supported.')


def get_num_transformer_layers(model):
    """
    Returns the number of transformer layers in the model.
    :param model: A language model subclassed by HuggingFace PreTrainedModel
    :return: Int
    """
    model_category = get_model_category(model)
    if model_category in ['llama', 'mistral', 'qwen']:
        return len(model.model.layers)          # 32



def get_model_max_len(model):
    """
    Returns the maximum sequence length of the model.
    :param model: A language model subclassed by HuggingFace PreTrainedModel
    :return: Int
    """
    model_category = get_model_category(model)
    if model_category in ['llama', 'mistral', 'qwen']:
        return model.config.max_position_embeddings


