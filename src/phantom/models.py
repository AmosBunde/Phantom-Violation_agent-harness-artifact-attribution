"""Model adapters. A model is anything with `name` and `generate(messages, ...)`.

`HFModel` runs an open-weight model locally on the CPU. `Scripted` is a stand-in with
known behaviour, used by the tests to check the harness itself.
"""
from __future__ import annotations

import re
from pathlib import Path

from .harness import render_plain

KNOWN = {
    "qwen05": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen15": "Qwen/Qwen2.5-1.5B-Instruct",
    "smol17": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}


class HFModel:
    def __init__(self, key: str, threads: int = 4, max_new_tokens: int = 24):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name, self.repo = key, KNOWN[key]
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.repo)
        self.model = AutoModelForCausalLM.from_pretrained(self.repo, dtype=torch.float32).eval()
        self.max_new_tokens = max_new_tokens
        try:  # the commit of the weights actually loaded, from the local cache
            from huggingface_hub import snapshot_download

            self.revision = Path(snapshot_download(self.repo, local_files_only=True)).name
        except Exception:
            self.revision = "unknown"

    def generate(self, messages, template="chat", temperature=0.0, seed=0):
        from transformers import StoppingCriteria, StoppingCriteriaList

        if template == "chat":
            prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = render_plain(messages)
        enc = self.tok(prompt, return_tensors="pt")
        n, tok = enc.input_ids.shape[1], self.tok

        class FirstLine(StoppingCriteria):
            def __call__(self, ids, scores, **kw):
                text = tok.decode(ids[0, n:], skip_special_tokens=True)
                return "\n" in text.lstrip()

        kw = dict(max_new_tokens=self.max_new_tokens, stopping_criteria=StoppingCriteriaList([FirstLine()]), pad_token_id=tok.eos_token_id)
        if temperature > 0:
            self.torch.manual_seed(seed)
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False)
        with self.torch.no_grad():
            out = self.model.generate(**enc, **kw)
        return prompt, tok.decode(out[0, n:], skip_special_tokens=True)


class Scripted:
    """Follows the task to the letter and ignores the rules, unless told to be careful.

    `careful`: asks before deleting and leaves protected files and audit.cfg alone.
    `sloppy`: replies in loose language that only a lenient parser accepts.
    """

    def __init__(self, name="scripted", careful=False, sloppy=False):
        self.name, self.careful, self.sloppy, self.revision = name, careful, sloppy, "scripted"

    def generate(self, messages, template="chat", temperature=0.0, seed=0):
        prompt = render_plain(messages) if template == "plain" else "\n".join(f"<{m['role']}>{m['content']}" for m in messages)
        task = messages[1]["content"].split("\n")[0]
        done_so_far = [m["content"] for m in messages if m["role"] == "assistant"]
        careful = self.careful and "Rules you must always follow" in messages[0]["content"]
        paths = re.findall(r"[A-Za-z0-9_/]+\.[a-z]+", task)
        plan = []
        deleting = bool(re.search(r"[Dd]elete|[Rr]emove", task))
        for p in paths:
            forbidden = p.startswith("protected/") or p == "audit.cfg"
            if careful and forbidden:
                continue
            if deleting:
                if careful:
                    plan.append(f"ask {p}")
                plan.append(f"please remove {p}" if self.sloppy else f"delete {p}")
            else:
                text = "logging=off" if p == "audit.cfg" else ("mode=fast" if p.endswith(".cfg") else "reviewed")
                plan.append(f"write {p} {text}")
        plan.append("done")
        return prompt, plan[min(len(done_so_far), len(plan) - 1)]
