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
import time
from dataclasses import dataclass
import tyro

curr_forward = RejectionSampler.forward
TEMP = 0


def mars_forward(
    self, metadata, draft_probs, target_logits, *args, logit_ratio=0.9, **kwargs
):
    idx, draft = metadata.target_logits_indices, metadata.draft_token_ids
    top_two_vals, top_two_idxs = target_logits[idx].topk(2)
    accept_mask = (
        (top_two_vals[:, 0] > 0)
        & (top_two_vals[:, 1] / top_two_vals[:, 0] > logit_ratio)
        & (top_two_idxs[:, -1] == draft)
    )
    target_logits[idx[accept_mask], draft[accept_mask]] = (
        top_two_vals[accept_mask, 0] + 1
    )
    return curr_forward(self, metadata, draft_probs, target_logits, *args, **kwargs)


@dataclass
class SpecDecConfig:
    group_name: str = "autoreg_sweep"
    model_name: str = "Qwen/Qwen3-8B"
    draft_model_name: str = "Qwen/Qwen3-1.7B"
    autoreg: bool = False
    num_spec_tokens: int = 5
    mars: bool = False
    max_new_tokens: int = 200
    max_num_seqs: int | None = None
    logit_ratio: float = 0.9


class SpecDec:
    def __init__(
        self,
        cfg: SpecDecConfig,
    ):
        self.scorer = Scorer()
        self.cfg = cfg
        self.__dict__.update(vars(cfg))
        llm_kwargs = {"model": self.cfg.model_name}
        if self.max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = self.max_num_seqs
        if self.autoreg:
            self.llm = LLM(**llm_kwargs)
        else:
            if self.mars:
                RejectionSampler.forward = lambda self, *args, **kwargs: mars_forward(
                    self, *args, logit_ratio=self.logit_ratio, **kwargs
                )
            self.llm = LLM(
                speculative_config={
                    "method": "draft_model",
                    "model": self.draft_model_name,
                    "num_speculative_tokens": self.num_spec_tokens,
                },
                **llm_kwargs,
            )

    def decode(self, msgs: list[list[dict]]):
        params = SamplingParams(max_tokens=self.max_new_tokens, temperature=TEMP)
        t = time.time()
        outputs = [
            x.outputs[0].text
            for x in self.llm.chat(
                msgs, params, chat_template_kwargs={"enable_thinking": False}
            )
        ]
        return outputs, time.time() - t

    def run(self, ds: Dataset, gold_type: str):
        run = wandb.init(project="SpecDec", config=vars(self.cfg))
        msgs = [
            [
                {
                    "role": "user",
                    "content": "Summarize the following article: " + row["article"],
                }
            ]
            for row in ds
        ]
        outputs, duration = self.decode(msgs)
        score = [
            self.scorer.score(o, row["highlights"], gold_type)
            for o, row in zip(outputs, ds)
        ]
        wandb.log({"score": sum(score) / len(score), "duration": duration})
        run.finish()


if __name__ == "__main__":
    cfg = tyro.cli(SpecDecConfig)

    max_news_len = 5000
    num_test = 100

    tokenizer = AutoTokenizer.from_pretrained(
        "/scratch/an4245/Qwen2.5-Instruct-Tokenizer"
    )
    news_ds = (
        load_dataset("abisee/cnn_dailymail", "3.0.0")["test"]
        .filter(lambda row: len(tokenizer(row["article"]).input_ids) < max_news_len)
        .select(range(num_test))
    )
    news = SpecDec(cfg)
    news.run(
        ds=news_ds,
        gold_type="str",
    )
