import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from datasets import Dataset
from torch.utils.data import DataLoader
import wandb
from utils.scorers import Scorer
from statistics import mean
import math
import time
from make_data import Data


class Head(torch.nn.Module):
    def __init__(
        self,
        d_draft: int,
        d: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.f = torch.nn.Linear((d_draft + d), 1, device=device, dtype=dtype)

    def forward(self, x_draft, x):
        x_draft, x = x_draft.to(self.f.weight.dtype), x.to(self.f.weight.dtype)
        y = self.f(torch.cat((x_draft, x), dim=-1))
        output = (y + torch.sigmoid(y)).squeeze(-1)
        return output


class EnsembleSpecdec:
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        model: AutoModelForCausalLM,
        draft_model: AutoModelForCausalLM,
        head_dtype: torch.dtype = torch.float32,
        lr: float = 5e-4,
        max_new_tokens: int = 200,
        load_dir: str = None,
    ):
        self.scorer = Scorer()
        self.tokenizer = tokenizer
        self.m = model
        self.device = self.m.device
        self.dm = draft_model
        self.m.requires_grad_(False)
        self.dm.requires_grad_(False)
        self.head = Head(
            self.dm.config.hidden_size,
            self.m.config.hidden_size,
            self.device,
            head_dtype,
        )
        if load_dir is not None: self.load(load_dir)
        self.head_optim = torch.optim.AdamW(self.head.parameters(), lr=lr)
        self.max_new_tokens = max_new_tokens
        self.v = len(self.tokenizer)

    def load(self, load_dir: str = None):
        self.head.load_state_dict(torch.load(load_dir, map_location=self.device))

    def collate_fn(self, batch):
        max_len = max([len(x["prompt_id"]) for x in batch])
        new_batch = {"prompt_id": [], "gold_str": [], "mask": []}
        for x in batch:
            p = x["prompt_id"]
            new_batch["prompt_id"].append(
                [self.tokenizer.pad_token_id] * (max_len - len(p)) + p
            )
            new_batch["gold_str"].append(x["gold_str"])
            new_batch["mask"].append([False] * (max_len - len(p)) + [True] * (len(p)))
        for key in new_batch:
            if key == "prompt_id":
                new_batch[key] = torch.tensor(new_batch[key], dtype=torch.long)
            if key == "mask":
                new_batch[key] = torch.tensor(new_batch[key], dtype=torch.bool)
        return new_batch

    def get_reward(
        self,
        prefix_len: int,
        gold_type: str,
        gold: list[str],
        prompt: torch.Tensor,
        end: list,
    ):
        rewards = []
        num_r = prompt.shape[0]
        for i in range(num_r):
            stop = prefix_len + sum(end[i])
            text = self.tokenizer.decode(
                prompt[i, prefix_len:stop], skip_special_tokens=True
            )
            reward = self.scorer.score(text, gold[i], gold_type)
            rewards.append(reward)
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        return rewards

    def get_loss(
        self,
        info: dict[AutoModelForCausalLM, dict],
        total_var: torch.Tensor,
        end: torch.Tensor,
        reward: torch.Tensor,
        eps: float,
        reg: float,
    ):
        w = self.head(info[self.dm]["h"], info[self.m]["h"])
        p, q = [info[x]["p"] for x in [self.m, self.dm]]
        adv = (reward - reward.mean()) / (reward.std() + eps)
        loss = end * (
            -adv[:, None] * (q + w * (p - q)).clamp(min=eps).log() + reg * w * total_var
        )
        num_r = end.shape[0]
        loss = (loss / num_r).sum()
        return loss

    @torch.no_grad
    def decode(self, prompt: torch.Tensor, mask: torch.Tensor, temp: float):
        num_r = prompt.shape[0]
        end = torch.full(
            size=(num_r,),
            fill_value=self.max_new_tokens,
            dtype=torch.long,
            device=self.device,
        )
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
        inputs = {
            "input_ids": prompt,
            "attention_mask": mask,
            "use_cache": True,
            "position_ids": pos_ids,
        }

        total_var = []
        info = {self.m: {}, self.dm: {}}
        for key in info:
            info[key] = {"cache": DynamicCache(), "h": [], "p": []}
        for i in range(self.max_new_tokens):
            p_info = {self.m: {}, self.dm: {}}
            for m in info:
                info[m]["h"].append(
                    m.model(
                        **inputs, past_key_values=info[m]["cache"]
                    ).last_hidden_state[:, -1]
                )
                p_info[m] = torch.softmax(
                    m.lm_head(info[m]["h"][-1])[:, : self.v].float() / temp, dim=-1
                )
            total_var.append(0.5 * (p_info[self.m] - p_info[self.dm]).abs().sum(dim=-1))
            w = self.head(info[self.dm]["h"][-1], info[self.m]["h"][-1])[:, None]
            preds = torch.multinomial((1 - w) * p_info[self.dm] + w * p_info[self.m], 1)
            for m in info:
                info[m]["p"].append(p_info[m].gather(1, preds).squeeze(1))
            prompt = torch.cat((prompt, preds), dim=1)

            end[
                (preds.squeeze(1) == self.tokenizer.eos_token_id)
                & (end == self.max_new_tokens)
            ] = i
            inputs["input_ids"] = preds
            inputs["position_ids"] = inputs["position_ids"][:, -1:] + 1
            inputs["attention_mask"] = torch.cat(
                (
                    inputs["attention_mask"],
                    torch.ones((num_r, 1), device=self.device, dtype=torch.bool),
                ),
                dim=1,
            )

            if (end < self.max_new_tokens).all():
                break

        end = torch.arange(len(total_var), device=self.device)[None] <= end[:, None]
        for key in info:
            for x in ["h", "p"]:
                info[key][x] = torch.stack(info[key][x], dim=1)
        total_var = torch.stack(total_var, dim=1)
        return info, total_var, end, prompt

    def train(
        self,
        ds: Dataset,
        gold_type: str = "int",
        save_dir: str = None,
        batch_size: int = 12,
        num_reps: int = 4,
        temp: float = 0.5,
        eps: float = 1e-8,
        reg: float = 0.3,
    ):

        run = wandb.init(project="Specdec")

        temp = max(temp, 0.01)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            collate_fn=self.collate_fn,
        )
        for batch in loader:
            prompt = (
                batch["prompt_id"].to(self.device).repeat_interleave(num_reps, dim=0)
            )
            prefix_len = prompt.shape[1]
            mask = batch["mask"].to(self.device).repeat_interleave(num_reps, dim=0)
            gold = [g for g in batch["gold_str"] for _ in range(num_reps)]
            info, total_var, end, prompt = self.decode(prompt, mask, temp)
            reward = self.get_reward(prefix_len, gold_type, gold, prompt, end.tolist())
            loss = self.get_loss(info, total_var, end, reward, eps, reg)
            self.head_optim.zero_grad()
            loss.backward()
            self.head_optim.step()
            wandb.log({"train-loss": loss.item()})

        if save_dir is not None:
            torch.save(self.head.state_dict(), save_dir)

        run.finish()
        return

    @torch.no_grad
    def validate(
        self,
        ds: Dataset,
        gold_type: str = "str",
        batch_size: int = 12,
        temp: float = 0.5,
        eps: float = 1e-8,
        reg: float = 0.3,
    ):
        run = wandb.init(project="Specdec")

        temp = max(temp, 0.01)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            collate_fn=self.collate_fn,
        )
        scores = []
        durations = []
        for batch in loader:
            prompt = batch["prompt_id"].to(self.device)
            prefix_len = prompt.shape[1]
            mask = batch["mask"].to(self.device)
            t = time.time()

            _, _, end, prompt = self.decode(prompt, mask, temp)
            durations.append(time.time() - t)
            reward = self.get_reward(
                prefix_len, gold_type, batch["gold_str"], prompt, end.tolist()
            )
            scores.extend(reward.tolist())
        wandb.log({"valid-score": mean(scores), "duration": mean(durations)})

        run.finish()
        return



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "mps" 
    draft_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        device_map=device,
        torch_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        device_map=device,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct"
    )
    

    news = EnsembleSpecdec(
        tokenizer,
        model,
        draft_model,
    )

    news_ds = Data(name="abisee/cnn_dailymail", tokenizer=tokenizer, max_len=1024)
    math_ds = Data(name="openai/gsm8k", tokenizer=tokenizer)

    news.train(news_ds.load(num_samples=5000, split="train"), save_dir="head", gold_type="str")
    news.load("head")
    news.validate(news_ds.load(num_samples=100, split="test"), gold_type="str", run_name="diversed_news_on_news")
    news.validate(math_ds.load(num_samples=100, split="test"), gold_type="int", run_name="diversed_news_on_math")
