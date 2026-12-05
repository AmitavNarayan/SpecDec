from dataclasses import dataclass
from typing import Callable
from transformers import AutoTokenizer
from datasets import load_dataset
@dataclass
class Data:
    name: str
    tokenizer: AutoTokenizer
    max_len: int = None
    config: str = "1.0.0"
    get_p: Callable[str, str] = lambda x: x["article"]
    get_g: Callable[str, str] = lambda x: x["highlights"]
    
    def load(self, split: str = "test", num_samples: int = None):
        ds = load_dataset(self.name, name=self.config, split=split)
        ds = ds.map(lambda row: {"prompt": self.get_p(row), "gold_str": self.get_g(row)}, remove_columns=ds.column_names)
        ds = ds.map(lambda row: {"prompt_id": self.tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=True, add_generation_prompt=True)['input_ids']},
                    remove_columns=["prompt"])
        if self.max_len is not None: ds = ds.filter(lambda row: len(row["prompt_id"]) <= self.max_len)
        if num_samples is not None: ds = ds.select(range(min(len(ds), num_samples)))
        return ds

