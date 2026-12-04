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
        autoreg: bool,
        num_spec_tokens: int,
        mars: bool,
        model_name: str,
        draft_model_name: str,
        max_new_tokens: int = 200,
        max_num_seqs: int = None,
        logit_ratio: float = 0.9,

    ):
        self.scorer = Scorer()
        self.max_num_seqs, self.max_new_tokens = max_num_seqs, max_new_tokens
        if autoreg: self.llm = LLM(model_name, max_num_seqs=max_num_seqs)
        else:
            if mars: RejectionSampler.forward = lambda self, *args, **kwargs: mars_forward(self, *args, logit_ratio=logit_ratio, **kwargs)
            self.llm = LLM(model_name, speculative_config={"method": "draft_model", "model": draft_model_name, "num_speculative_tokens": num_spec_tokens})
        self.max_new_tokens = max_new_tokens
        

    def decode(self, msgs: list[list[dict]]):
        params = SamplingParams(max_tokens = self.max_new_tokens, temperature=TEMP)   
        t = time.time()
        outputs = [x.outputs[0].text for x in self.llm.chat(msgs, params, chat_template_kwargs={"enable_thinking": False})]
        return outputs, time.time() - t

    def run(self, ds: Dataset, gold_type: str, group_name: str):
        run = wandb.init(project="Specdec", group_name=group_name, config={"max_num_seqs": self.max_num_seqs, "num_spec_tokens": self.num_spec_tokens})
        msgs = [[{"role": "user", "content": "Summarize the following article: " + row["article"]}] for row in ds]  
        outputs, duration = self.decode(msgs)
        score = [self.scorer.score(o, row["highlights"], gold_type) for o, row in zip(outputs, ds)]  
        wandb.log({"score": sum(score) / len(score), "duration": duration})  
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mars", action="store_true")
    parser.add_argument("--num-spec-tokens", type=int)
    parser.add_argument("--autoreg", action="store_true")
    parser.add_argument("--max-num-seqs", type=int)
    args = parser.parse_args()  
    model_name = "Qwen/Qwen3-8B"
    draft_model_name = "Qwen/Qwen3-1.7B"


    num_test = 100
    max_news_len = 5000  

    tokenizer = AutoTokenizer.from_pretrained("/scratch/an4245/Qwen2.5-Instruct-Tokenizer")
    news_ds = load_dataset("abisee/cnn_dailymail", "3.0.0")["test"].filter(lambda row: len(tokenizer(row["article"]).input_ids) < max_news_len).select(range(num_test))
    news = SpecDec(args.autoreg, args.num_spec_tokens, args.mars, model_name, draft_model_name, max_num_seqs=args.max_num_seqs)   
    news.run(
        ds=news_ds,
        gold_type="str",
        run_name="no-spec",
    )