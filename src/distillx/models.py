"""Optional Hugging Face backend. Dependencies are imported only when used."""
import hashlib, json

def dependencies():
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as e:
        raise RuntimeError("Install the optional model backend: pip install -e .[models]") from e
    return torch, AutoTokenizer, AutoModelForCausalLM

def load_tokenizer(model, revision=None):
    _, tokenizer, _ = dependencies()
    return tokenizer.from_pretrained(model, revision=revision)

def load_model(model, revision=None, device="cpu"):
    torch, _, cls = dependencies()
    result=cls.from_pretrained(model,revision=revision)
    return result.to(device)

def tokenizer_fingerprint(tokenizer):
    payload={"vocab":tokenizer.get_vocab(),"special_tokens":tokenizer.special_tokens_map,"chat_template":tokenizer.chat_template}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()

def ensure_alignment(a,b):
    if tokenizer_fingerprint(a)!=tokenizer_fingerprint(b):
        raise ValueError("Tokenizers differ; direct token-level KL requires identical vocabulary, special tokens and chat template")

def prompt_ids(tokenizer, text):
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template; configure a supported chat model")
    return tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=True,add_generation_prompt=True)
