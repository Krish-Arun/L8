import torch

class RouterLogger:
    def __init__(self):
        self.records = []

    def hook(self, module, inputs, outputs):
        logits = outputs[0]
        probs = torch.softmax(logits, dim=-1)

        top2 = torch.topk(probs, k=2, dim=-1)

        self.records.append({
            "experts": top2.indices.detach().cpu(),
            "weights": top2.values.detach().cpu(),
            "entropy": -(probs * torch.log(probs + 1e-9)).sum(dim=-1).detach().cpu()
        })
