import torch
from transformers import AutoModelForCausalLM, AutoTokenizer 
from datasets import Dataset, load_dataset
import re
import wandb
from utils.scorers import Scorer
from vllm import LLM, SamplingParams
from vllm.v1.sample.rejection_sampler import RejectionSampler
 
curr_forward = RejectionSampler.forward

def mars_forward(metadata: SpecDecodeMetadata,
    draft_probs: Optional[Tensor],
    target_logits: Tensor,
    bonus_token_ids: Tensor,
    sampling_metadata: SamplingMetadata,
    logit_ratio) -> torch.Tensor:
    top_two_vals, top_two_idxs = target_logits.topk(2)
    accept_mask = top_two_vals[:, 1] / top_two_vals[:, 0] > logit_ratio and top_two_idxs[:, -1] == draft_probs.argmax(-1)
    target_logits[accept_mask] = top_two_vals[accept_mask][:, 1]
    return curr_forward(metadata, draft_probs, target_logits, bonus_token_ids, sampling_metadata)

RejectionSampler.forward = mars_forward
class EnsembleSpecdec:
    def __init__(
        self,
        model_path: str,
        draft_model_path: str,
        max_new_tokens: int = 200,
        logit_ratio: float = 0.9
    ):
        self.llm = LLM(model_path, speculative_config={"method": "draft_model", "model": draft_model_path})
        self.max_new_tokens = max_new_tokens
        self.scorer = Scorer()

    def decode(self, msgs: list[str]):
        params = [SamplingParams(max_tokens = self.max_new_tokens, temperature=0) for _ in prompts]
        outputs = [x.outputs[0].text for x in self.llm.chat(msgs, params)]
        return outputs

    def run(self, ds: Dataset, gold_type: str) {
        ds = ds.map(lambda row: row["article"] = "Summarize the following article. " + row["article"])
        outputs = self.decode(ds["article"])
        score = [self.scorer.score(o, row["highlights"]) for o, row in zip(outputs, ds)]
        wandb.log(f"score: {score}")
    }

if __name__ == "__main__":
    draft_model = AutoModelForCausalLM.from_pretrained(
        "/scratch/an4245/Qwen2.5-1.5B-Instruct", device_map="cuda", dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(
        "/scratch/an4245/Qwen2.5-7B-Instruct", device_map="cuda", dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "/scratch/an4245/Qwen2.5-Instruct-Tokenizer"
    )

    num_train = 5000
    max_news_len = 1024

    news_ds = load_dataset("abisee/cnn_dailymail")["test"].filter(lambda row: len(row["article"]) < max_news_len).select(range(num_train))
    news = EnsembleSpecdec(tokenizer, model, draft_model)
    news.run(
        ds=news_ds,
        gold_type="str",
    )