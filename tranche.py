"""Load and use the released LenderBench models (Tranche-0.15B, Tranche-2B, Tranche-Terms-0.15B and the ablation models).

    from tranche import Tranche
    m = Tranche("areevai/tranche-0.15b")             # Hub id or local folder
    m.rank("Acme Software Holdings, LLC", "2026Q2", existing_lenders=["Ares"])[:5]

    t = Tranche("areevai/tranche-terms-0.15b")
    t.terms(borrower="Acme Software Holdings, LLC", lender="Ares", seniority="first_lien", facility="term_loan",
            quarter="2026Q2", industry="Software", ref_rate="SOFR", principal=25e6, market_spread_prev=500)

A model folder holds the fine-tuned text model (or a LoRA adapter), `head.safetensors`, `tranche_config.json` and, for
hybrid models, the linear component as plain arrays (`lr_stack.npz`, `lr_vocab.json`). Nothing is unpickled.
Needs torch, transformers, safetensors, numpy, scipy and scikit-learn (and peft for adapter models).
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

CLIP = float(np.log(9999.0))   # training clipped the linear model's probabilities to [1e-4, 1 - 1e-4]


def _missing(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def _s(x, alt="unknown"):
    """Text for an optional field. A missing value is written "nan", as it was in training; an empty string becomes `alt`."""
    return "nan" if _missing(x) else (x or alt)


class Tranche:
    def __init__(self, path, device=None):
        p = Path(path)
        if not p.is_dir():
            from huggingface_hub import snapshot_download
            p = Path(snapshot_download(str(path)))
        self.cfg = c = json.loads((p / "tranche_config.json").read_text())
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(p)
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        if c["pool"] == "last": self.tok.padding_side = "right"
        if c["lora"]:
            from peft import PeftModel
            self.body = PeftModel.from_pretrained(AutoModel.from_pretrained(c["base_model"], torch_dtype=torch.bfloat16), p)
        else:
            self.body = AutoModel.from_pretrained(p)
        h = c["hidden"]
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h + c["n_num"], h), nn.GELU(), nn.Linear(h, c["n_out"]))
        self.head.load_state_dict(load_file(p / "head.safetensors"))
        self.body.to(self.dev).eval(); self.head.to(self.dev).eval()
        self.candidates = c.get("candidates"); self.lr = None
        if c.get("stack_lr"):
            from sklearn.feature_extraction.text import CountVectorizer
            z = np.load(p / "lr_stack.npz"); vocab = json.loads((p / "lr_vocab.json").read_text())
            self.lr = {"cv": CountVectorizer(analyzer="char_wb", ngram_range=(2, 5), vocabulary=vocab), "idf": z["idf"].astype(np.float64),
                       "coef": z["coef"].astype(np.float64), "intercept": z["intercept"].astype(np.float64), "scale": float(z["scale"])}

    # ------------------------------------------------------------ shared

    @torch.no_grad()
    def _forward(self, texts, num=None, skip=None, bs=64):
        c = self.cfg; outs = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], truncation=True, max_length=c["max_len"], padding=True, return_tensors="pt").to(self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.startswith("cuda")):
                x = self.body(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
                if c["pool"] == "last":
                    v = x[torch.arange(x.size(0), device=x.device), b["attention_mask"].sum(1) - 1]
                else:
                    m = b["attention_mask"].unsqueeze(-1).to(x.dtype); v = (x * m).sum(1) / m.sum(1).clamp(min=1)
                v = v.float()
                if num is not None: v = torch.cat([v, torch.as_tensor(num[i:i + bs], dtype=torch.float32, device=self.dev)], 1)
                out = self.head(v)
            out = out.float()
            if skip is not None: out = out + torch.as_tensor(skip[i:i + bs], dtype=torch.float32, device=self.dev)
            outs.append(out.cpu())
        return torch.cat(outs).numpy()

    # ------------------------------------------------------------ lender matching

    def _incumbent_matrix(self, rows):
        idx = {k: i for i, k in enumerate(self.candidates)}; inc = np.zeros((len(rows), len(idx)), np.float32)
        for r, row in enumerate(rows):
            for k in row.get("existing_lenders") or []:
                if k in idx: inc[r, idx[k]] = 1
        return inc

    def _lr_logits(self, rows, inc):
        from scipy import sparse
        from sklearn.preprocessing import normalize
        L = self.lr; X = L["cv"].transform([r["borrower"].lower() for r in rows]).astype(np.float64)
        X.data = np.log(X.data) + 1; X = normalize(X.multiply(L["idf"]).tocsr(), norm="l2")
        z = sparse.hstack([X, sparse.csr_matrix(inc)]).tocsr() @ L["coef"].T + L["intercept"]
        return np.clip(np.asarray(z), -CLIP, CLIP).astype(np.float32)

    def score_matching(self, rows):
        """rows: dicts with borrower, quarter (e.g. "2026Q2") and optional existing_lenders. Returns an array of scores,
        one column per entry of `self.candidates`, with existing lenders set to -inf."""
        texts = ["\n".join([f"Borrower: {r['borrower']}", f"Quarter: {r['quarter']}",
                            "Existing lenders: " + (", ".join(r.get("existing_lenders") or []) or "none")]) for r in rows]
        inc = self._incumbent_matrix(rows); num = skip = None
        if self.lr is not None:
            skip = self._lr_logits(rows, inc); num = skip / self.lr["scale"]
        return np.where(inc > 0, -np.inf, self._forward(texts, num, skip))

    def rank(self, borrower, quarter, existing_lenders=()):
        """Candidate lender groups for one borrower-quarter, most likely new lender first, as (name, score) pairs."""
        s = self.score_matching([{"borrower": borrower, "quarter": quarter, "existing_lenders": list(existing_lenders)}])[0]
        return [(self.candidates[j], float(s[j])) for j in np.argsort(-s, kind="stable") if np.isfinite(s[j])]

    # ------------------------------------------------------------ loan terms

    def score_terms(self, rows):
        """rows: dicts with borrower, lender, seniority, facility, quarter and optional industry, ref_rate, principal (USD)
        and market_spread_prev (median new-loan spread in the previous quarter, bps). Returns spread (bps) and maturity
        (years) as 10/50/90% quantiles, and the probability of a PIK component."""
        c = self.cfg; st = c["stats"]; texts = []; num = []; mkt = []
        for r in rows:
            m = r.get("market_spread_prev"); has = not _missing(m)
            parts = [f"Borrower: {r['borrower']}", f"Industry: {_s(r.get('industry'))}", f"Lender: {r['lender']}",
                     f"Loan: {r['seniority'].replace('_', ' ')}, {r['facility'].replace('_', ' ')}", f"Reference rate: {_s(r.get('ref_rate'))}",
                     f"Quarter: {r['quarter']}"]
            if has: parts.append(f"Median new-loan spread last quarter: {m:.0f} bps")
            texts.append("\n".join(parts)); m = float(m) if has else c["market_fill"]; mkt.append(m)
            p = r.get("principal"); logp = np.log10(c["principal_fill"] if _missing(p) else max(float(p), 1.0))
            num.append([(logp - st["logp"][0]) / st["logp"][1], (m - st["mkt"][0]) / st["mkt"][1]])
        out = self._forward(texts, np.array(num, np.float32)); mkt = np.array(mkt)[:, None]
        s, y = st["spread_bps"], st["years_to_maturity"]
        return {"spread_bps": out[:, 0:3] * s[1] + s[0] + mkt, "years_to_maturity": out[:, 3:6] * y[1] + y[0], "pik_probability": 1 / (1 + np.exp(-out[:, 6]))}

    def terms(self, **row):
        o = self.score_terms([row]); q = ("q10", "q50", "q90")
        return {"spread_bps": dict(zip(q, map(float, o["spread_bps"][0]))), "years_to_maturity": dict(zip(q, map(float, o["years_to_maturity"][0]))),
                "pik_probability": float(o["pik_probability"][0])}
