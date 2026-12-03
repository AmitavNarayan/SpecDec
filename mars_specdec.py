import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset, load_dataset
import re
import wandb
from utils.scorers import Scorer
from vllm import LLM, SamplingParams
from vllm.v1.sample.rejection_sampler import RejectionSampler
import argparse
import time

curr_forward = RejectionSampler.forward
TEMP = 0
def mars_forward(self, metadata, draft_probs, target_logits, *args, logit_ratio=0.9, **kwargs):
    idx, draft = metadata.target_logits_indices, metadata.draft_token_ids
    top_two_vals, top_two_idxs = target_logits[idx].topk(2)
    accept_mask = (top_two_vals[:, 0] > 0) & (top_two_vals[:, 1] / top_two_vals[:, 0] > logit_ratio) & (top_two_idxs[:, -1] == draft)
    target_logits[idx[accept_mask], draft[accept_mask]] = top_two_vals[accept_mask, 0] + 1
    return curr_forward(self, metadata, draft_probs, target_logits, *args, **kwargs)   

class SpecDec:
    def __init__(
        self,
        num_spec_tokens: int,
        mars: bool,
        model_path: str,
        draft_model_path: str,
        max_new_tokens: int = 200,
        logit_ratio: float = 0.9,

    ):
        self.mars = mars
        self.num_spec_tokens = num_spec_tokens
        if mars: RejectionSampler.forward = lambda self, *args, **kwargs: mars_forward(self, *args, logit_ratio=logit_ratio, **kwargs)
        self.llm = LLM(model_path, speculative_config={"method": "draft_model", "model": draft_model_path, "num_speculative_tokens": num_spec_tokens})
        self.max_new_tokens = max_new_tokens
        self.scorer = Scorer()

    def decode(self, msgs: list[list[dict]]):
        params = SamplingParams(max_tokens = self.max_new_tokens, temperature=TEMP)   
        t = time.time()
        outputs = [x.outputs[0].text for x in self.llm.chat(msgs, params)]
        return outputs, time.time() - t

    def run(self, ds: Dataset, gold_type: str):
        run = wandb.init(project="Specdec", config={"mars": self.mars, "num_spec_tokens": self.num_spec_tokens})
        msgs = [[{"role": "user", "content": "Summarize the following article: " + row["article"]}] for row in ds]  
        outputs, duration = self.decode(msgs)
        score = [self.scorer.score(o, row["highlights"], gold_type) for o, row in zip(outputs, ds)]  
        wandb.log({"score": sum(score) / len(score), "duration": duration})  
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mars", action="store_true")
    parser.add_argument("--num_spec_tokens", type=int)
    args = parser.parse_args()  
    draft_model_path = "/scratch/an4245/Qwen2.5-1.5B-Instruct"
    model_path = "/scratch/an4245/Qwen2.5-7B-Instruct"

    num_train = 5000
    max_news_len = 5000  

    tokenizer = AutoTokenizer.from_pretrained("/scratch/an4245/Qwen2.5-Instruct-Tokenizer")
    news_ds = load_dataset("abisee/cnn_dailymail", "3.0.0")["test"].filter(lambda row: len(tokenizer(row["article"]).input_ids) < max_news_len).select(range(num_train))
    news = SpecDec(args.num_spec_tokens, args.mars, model_path, draft_model_path)   
    news.run(
        ds=news_ds,
        gold_type="str",
    )