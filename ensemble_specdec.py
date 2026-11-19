import torch
from transformers import AutoModelForCausalLM
from datasets import Dataset
class Head(torch.nn.Module):
    def __init__(self, d_p: int, d_q: int, device: str, dtype: torch.dtype):
        self.f = torch.nn.Linear((d_p+d_q), 1)
    def forward(self, x_p, x_q):
        output = torch.nn.functional.relu(self.f(torch.cat((x_p, x_q), dim=-1)))
        return output
class EnsembleSpecdec():
    def __init__(self, model: AutoModelForCausalLM, 
                 draft_model: AutoModelForCausalLM):
        self.model = model
        self.device = self.model.device
        self.draft_model = draft_model

    def train(self, train_dataset: Dataset):
        
    @torch.no_grad
    def decode (self, draft_len: int, tokens: torch.Tensor):
        draft_tokens = self.draft_model.generate(input_ids=tokens[None], do_sample=False, max_new_tokens=draft_len).squeeze(0)
        model_probs = torch.softmax(self.model(input_ids=draft_tokens[None]).logits[0], dim=-1)
        n = draft_tokens.shape[0]
        p = tokens.shape[0]
        t = p
        while t < n:
            if torch.rand(1) > model_probs[t-1][draft_tokens[t]]: 
                break
            t += 1
        if t < n: model_probs[t-1][draft_tokens[t]] = 0
        draft_tokens = draft_tokens[p:t]
        draft_tokens = torch.cat((draft_tokens, torch.multinomial(model_probs[t-1], 1)))
        return draft_tokens

    




    