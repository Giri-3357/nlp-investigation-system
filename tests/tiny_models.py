"""Tiny random transformer models built locally, so the model code is tested without downloads.

They produce meaningless scores; the tests check shapes, label handling, span decoding,
generation and training, i.e. that our code drives the libraries correctly.
"""
from pathlib import Path

WORDS = ("the a of and to in for is was were revenue net income fiscal year quarter nvidia amd intel tsmc "
         "supplier wafers acquired acquisition xilinx ceo chief executive officer risk export controls data center "
         "billion million increased decreased compared 2023 2024 60.9 22.1 who what which company report reported "
         "our we us gross margin research development cash market demand supply chain foundry manufactures").split()


def make_tokenizer(path):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<|im_start|>", "<|im_end|>"]
                                         + sorted(set(WORDS)) + list("abcdefghijklmnopqrstuvwxyz0123456789.,?$%'-()"))}
    tok = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]", max_input_chars_per_word=50))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]", eos_token="[SEP]",
                                   model_input_names=["input_ids", "token_type_ids", "attention_mask"])
    fast.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }} {{ m['content'] }}<|im_end|>{% endfor %}"
                          "{% if add_generation_prompt %}<|im_start|>assistant{% endif %}")
    fast.save_pretrained(path)
    return fast


def bert_config(tokenizer, **kw):
    from transformers import BertConfig
    return BertConfig(vocab_size=len(tokenizer) + 16, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=64, max_position_embeddings=512, **kw)


def build_all(root):
    """{kind: path} for reranker (1 label), nli (3 named labels), qa, generator, classifier base."""
    import torch
    from transformers import (BertForQuestionAnswering, BertForSequenceClassification, BertModel, LlamaConfig,
                              LlamaForCausalLM)
    torch.manual_seed(0)
    root = Path(root)
    paths = {}
    for kind in ("reranker", "nli", "qa", "generator", "classifier_base"):
        p = root / kind
        p.mkdir(parents=True, exist_ok=True)
        tok = make_tokenizer(p)
        if kind == "reranker":
            BertForSequenceClassification(bert_config(tok, num_labels=1)).save_pretrained(p)
        elif kind == "nli":
            cfg = bert_config(tok, num_labels=3, id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
                              label2id={"contradiction": 0, "entailment": 1, "neutral": 2})
            BertForSequenceClassification(cfg).save_pretrained(p)
        elif kind == "qa":
            BertForQuestionAnswering(bert_config(tok)).save_pretrained(p)
        elif kind == "classifier_base":
            BertModel(bert_config(tok)).save_pretrained(p)
        else:
            cfg = LlamaConfig(vocab_size=len(tok) + 16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                              num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=2048,
                              pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            LlamaForCausalLM(cfg).save_pretrained(p)
        paths[kind] = str(p)
    return paths
