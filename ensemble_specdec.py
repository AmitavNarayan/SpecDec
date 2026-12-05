import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader
import wandb
from utils.scorers import Scorer
from statistics import mean
import math
import time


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
        if load_dir is not None:
            self.head.load_state_dict(torch.load(load_dir))
        self.head_optim = torch.optim.AdamW(self.head.parameters(), lr=lr)
        self.max_new_tokens = max_new_tokens
        self.v = len(self.tokenizer)

    def collate_fn(self, batch):
        max_len = max([len(x["prompt_ids"]) for x in batch])
        new_batch = {"prompt_ids": [], "gold": [], "mask": []}
        for x in batch:
            p = x["prompt_ids"]
            new_batch["prompt_ids"].append(
                [self.tokenizer.pad_token_id] * (max_len - len(p)) + p
            )
            new_batch["gold"].append(x["gold"])
            new_batch["mask"].append([False] * (max_len - len(p)) + [True] * (len(p)))
        for key in new_batch:
            if key == "prompt_ids":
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
                batch["prompt_ids"].to(self.device).repeat_interleave(num_reps, dim=0)
            )
            prefix_len = prompt.shape[1]
            mask = batch["mask"].to(self.device).repeat_interleave(num_reps, dim=0)
            gold = [g for g in batch["gold"] for _ in range(num_reps)]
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
            prompt = batch["prompt_ids"].to(self.device)
            prefix_len = prompt.shape[1]
            mask = batch["mask"].to(self.device)
            t = time.time()

            _, _, end, prompt = self.decode(prompt, mask, temp)
            durations.append(time.time() - t)
            reward = self.get_reward(
                prefix_len, gold_type, batch["gold"], prompt, end.tolist()
            )
            scores.extend(reward.tolist())
        wandb.log({"valid-score": mean(scores), "duration": mean(durations)})

        run.finish()
        return


def load_data(
    tokenizer: AutoTokenizer,
    num_samples: int,
    split: str,
    ds_name: str,
    max_len: int = None,
    p_name: str = "question",
    g_name: str = "answer",
    config: str = None,
    q_prefix: str = "",
):
    q_fn = lambda text: tokenizer.apply_chat_template(
        [{"role": "user", "content": q_prefix + text}],
        tokenize=True,
        add_generation_prompt=True,
    )
    g_fn = lambda text: text.split("####")[-1].strip() if "####" in text else text
    ds = load_dataset(ds_name, name=config, split=split)
    ds = ds.map(
        lambda row: {"prompt_ids": q_fn(row[p_name]), "gold": row[g_name]},
    )
    if max_len is not None:
        ds = ds.filter(lambda row: len(row["prompt_ids"]) < max_len)
    ds = ds.select(range(min(num_samples, len(ds))))
    return ds


if __name__ == "__main__":
    draft_model = AutoModelForCausalLM.from_pretrained(
        "/scratch/an4245/Qwen2.5-1.5B-Instruct",
        device_map="cuda",
        torch_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        "/scratch/an4245/Qwen2.5-7B-Instruct",
        device_map="cuda",
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "/scratch/an4245/Qwen2.5-Instruct-Tokenizer"
    )

    num_test = 100
    max_len = 1024

    news_ds = load_data(
        tokenizer,
        num_test,
        "test",
        "abisee/cnn_dailymail",
        max_len=max_len,
        p_name="article",
        g_name="highlights",
        config="3.0.0",
        q_prefix="Summarize the following article. ",
    )
    math_ds = load_data(
        tokenizer,
        num_test,
        "test",
        "openai/gsm8k",
        max_len=max_len,
        config="main",
        q_prefix="Answer the following question and give a single numeric value. ",
    )

    news = EnsembleSpecdec(
        tokenizer,
        model,
        draft_model,
    )
    news.train("/scratch/an4245/res-head")
    news.validate(news_ds)
    news.validate(math_ds, gold_type="int")
