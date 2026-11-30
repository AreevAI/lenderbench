"""Further features for improve.py, cached per cut-off year. Same rule: an event in quarter Q sees quarters before Q only.

  hlr       score of a logistic regression that predicts, from a borrower's name, which candidates hold it; fitted each quarter on
            every borrower held before that quarter (borrowers with an event in the quarter left out), 2-3 times the names the event model sees
  p_wide    how widely held the candidate's portfolio names are (mean number of holders per name, last quarter)
  b_other   number of lender groups outside the candidate list that held the borrower last quarter
"""
import time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
import common as C
import improve as I

N, M, q, L, bk = I.N, I.M, I.q, I.L, I.bk


def extras(cut):
    f = I.CACHE / f"extra_{cut}_lag{L}.npz"
    if f.exists(): return dict(np.load(f))
    t0 = time.time(); h = I.load_holdings()
    keys = pd.Index(pd.unique(np.concatenate([h.borrower_key.values, bk]))); kidx = pd.Series(np.arange(len(keys)), index=keys); Bn = len(keys)
    h["b"] = kidx.reindex(h.borrower_key).values; eb = kidx.reindex(bk).values; cand = h.manager.isin(I.managers).values; h["j"] = h.manager.map(I.midx).fillna(-1).astype(int)
    name_of = h.groupby("b").borrower.first().reindex(range(Bn)); ev = pd.Series(I.m.borrower.values, index=eb).groupby(level=0).first()
    name_of = name_of.where(name_of.notna(), ev.reindex(range(Bn))).fillna("").str.lower().values
    out = {"hlr": np.zeros((N, M), np.float32), "p_wide": np.full((N, M), np.nan, np.float32), "b_other": np.zeros(N, np.float32)}
    hq, hb, hj = h.q.values, h.b.values, h.j.values
    for qq in np.unique(q):
        rows = np.where(q == qq)[0]; lim = qq - L; mk = (hq < lim) & cand
        if mk.sum() < 500: continue
        EV = sparse.csr_matrix((np.ones(mk.sum(), np.float32), (hb[mk], hj[mk])), shape=(Bn, M)).sign().toarray()
        trainb = np.setdiff1d(np.where(EV.sum(1) > 0)[0], eb[rows]); cols = EV[trainb].sum(0) >= 3
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(name_of[trainb])
        clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=I.JOBS).fit(vec.transform(name_of[trainb]), EV[trainb][:, cols])
        p = np.clip(clf.predict_proba(vec.transform(I.txt[rows])), 1e-4, 1 - 1e-4); s = np.full((len(rows), M), np.log(1e-4 / (1 - 1e-4)), np.float32); s[:, cols] = np.log(p / (1 - p)); out["hlr"][rows] = s
        m1 = hq == lim - 1; allm = pd.factorize(h.manager.values)[0]
        P1 = sparse.csr_matrix((np.ones(m1.sum(), np.float32), (hb[m1], allm[m1])), shape=(Bn, allm.max() + 1)).sign(); nh = np.asarray(P1.sum(1)).ravel()
        c1 = m1 & cand; Pc = sparse.csr_matrix((np.ones(c1.sum(), np.float32), (hb[c1], hj[c1])), shape=(Bn, M)).sign()
        out["p_wide"][rows] = (Pc.T @ nh) / np.maximum(np.asarray(Pc.sum(0)).ravel(), 1)
        out["b_other"][rows] = nh[eb[rows]] - np.asarray(Pc[eb[rows]].sum(1)).ravel()
        print(f"  extra {pd.Period(ordinal=qq, freq='Q')} {time.time() - t0:.0f}s", flush=True)
    np.savez(f, **out); return out


def extras2(cut):
    """hlr4: as hlr, but the label is a relationship that started in the four quarters before (who is taking names like this now).
    hlrw: as hlr with word 1-2-grams instead of character n-grams."""
    f = I.CACHE / f"extra2_{cut}_lag{L}.npz"
    if f.exists(): return dict(np.load(f))
    t0 = time.time(); h = I.load_holdings(); h = h[h.manager.isin(I.managers)].copy()
    keys = pd.Index(pd.unique(np.concatenate([h.borrower_key.values, bk]))); kidx = pd.Series(np.arange(len(keys)), index=keys); Bn = len(keys)
    h["b"] = kidx.reindex(h.borrower_key).values; eb = kidx.reindex(bk).values; h["j"] = h.manager.map(I.midx)
    name_of = h.groupby("b").borrower.first().reindex(range(Bn)); ev = pd.Series(I.m.borrower.values, index=eb).groupby(level=0).first()
    name_of = name_of.where(name_of.notna(), ev.reindex(range(Bn))).fillna("").str.lower().values
    first = h.groupby(["b", "j"]).q.min().reset_index(); out = {"hlr4": np.zeros((N, M), np.float32), "hlrw": np.zeros((N, M), np.float32)}
    lo = np.log(1e-4 / (1 - 1e-4))

    def fit_pred(vec, Xb, lab, rows):
        cols = lab.sum(0) >= 3; s = np.full((len(rows), M), lo, np.float32)
        if cols.sum() < 2: return s
        clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=300), n_jobs=I.JOBS).fit(Xb, lab[:, cols])
        p = np.clip(clf.predict_proba(vec.transform(I.txt[rows])), 1e-4, 1 - 1e-4); s[:, cols] = np.log(p / (1 - p)); return s

    for qq in np.unique(q):
        rows = np.where(q == qq)[0]; lim = qq - L; fm = first[first.q < lim]
        if len(fm) < 500: continue
        EV = sparse.csr_matrix((np.ones(len(fm), np.float32), (fm.b.values, fm.j.values)), shape=(Bn, M)).toarray()
        f4 = fm[fm.q >= lim - 4]; E4 = sparse.csr_matrix((np.ones(len(f4), np.float32), (f4.b.values, f4.j.values)), shape=(Bn, M)).toarray()
        tb = np.setdiff1d(np.where(EV.sum(1) > 0)[0], eb[rows])
        v1 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000).fit(name_of[tb]); out["hlr4"][rows] = fit_pred(v1, v1.transform(name_of[tb]), E4[tb], rows)
        v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(name_of[tb]); out["hlrw"][rows] = fit_pred(v2, v2.transform(name_of[tb]), EV[tb], rows)
        print(f"  extra2 {pd.Period(ordinal=qq, freq='Q')} {time.time() - t0:.0f}s", flush=True)
    np.savez(f, **out); return out


def extras3(cut):
    """hlre: as hlr, on a frozen general-purpose sentence embedding of the borrower name (BAAI/bge-small-en-v1.5) instead of n-grams.
    emb_knn: similarity-weighted share of the 20 nearest earlier-held names (embedding cosine) that the candidate held."""
    f = I.CACHE / f"extra3_{cut}_lag{L}.npz"
    if f.exists(): return dict(np.load(f))
    import torch
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time(); h = I.load_holdings(); h = h[h.manager.isin(I.managers)].copy()
    keys = pd.Index(pd.unique(np.concatenate([h.borrower_key.values, bk]))); kidx = pd.Series(np.arange(len(keys)), index=keys); Bn = len(keys)
    h["b"] = kidx.reindex(h.borrower_key).values; eb = kidx.reindex(bk).values; h["j"] = h.manager.map(I.midx)
    name_of = h.groupby("b").borrower.first().reindex(range(Bn)); ev = pd.Series(I.m.borrower.values, index=eb).groupby(level=0).first()
    name_of = name_of.where(name_of.notna(), ev.reindex(range(Bn))).fillna("").values
    ef = I.CACHE / "bge_small_names.npy"
    if ef.exists(): Eb, Ee = np.load(ef), np.load(I.CACHE / "bge_small_events.npy")
    else:
        tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5"); mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").eval()
        dev = "mps" if torch.backends.mps.is_available() else "cpu"; mod.to(dev)
        def emb(names):
            o = []
            with torch.no_grad():
                for i in range(0, len(names), 256):
                    x = tok(list(names[i:i + 256]), padding=True, truncation=True, max_length=32, return_tensors="pt").to(dev); o.append(torch.nn.functional.normalize(mod(**x).last_hidden_state[:, 0], dim=-1).cpu().numpy())
            return np.concatenate(o).astype(np.float32)
        Eb, Ee = emb(name_of), emb(I.m.borrower.values); np.save(ef, Eb); np.save(I.CACHE / "bge_small_events.npy", Ee)
    first = h.groupby(["b", "j"]).q.min().reset_index(); out = {"hlre": np.zeros((N, M), np.float32), "emb_knn": np.zeros((N, M), np.float32)}; lo = np.log(1e-4 / (1 - 1e-4))
    for qq in np.unique(q):
        rows = np.where(q == qq)[0]; lim = qq - L; fm = first[first.q < lim]
        if len(fm) < 500: continue
        EV = sparse.csr_matrix((np.ones(len(fm), np.float32), (fm.b.values, fm.j.values)), shape=(Bn, M)).toarray(); tb = np.setdiff1d(np.where(EV.sum(1) > 0)[0], eb[rows]); cols = EV[tb].sum(0) >= 3
        clf = OneVsRestClassifier(LogisticRegression(C=10.0, max_iter=500), n_jobs=I.JOBS).fit(Eb[tb] * 4, EV[tb][:, cols])
        p = np.clip(clf.predict_proba(Ee[rows] * 4), 1e-4, 1 - 1e-4); s = np.full((len(rows), M), lo, np.float32); s[:, cols] = np.log(p / (1 - p)); out["hlre"][rows] = s
        S = Ee[rows] @ Eb[tb].T; top = np.argpartition(-S, 19, 1)[:, :20]; w = np.maximum(np.take_along_axis(S, top, 1) - 0.5, 0)
        out["emb_knn"][rows] = np.einsum("nk,nkm->nm", w, EV[tb][top]) / np.maximum(w.sum(1, keepdims=True), 1e-6)
        print(f"  extra3 {pd.Period(ordinal=qq, freq='Q')} {time.time() - t0:.0f}s", flush=True)
    np.savez(f, **out); return out
