"""The shadow trace: run a task through an open-weights model and record what drove each label.

Needs the `interp` extra (torch, transformer-lens, sae-lens). Nothing else in the package
imports this module, so the rule engine, CLI, app and CI run without torch.

For each data item and each prompt variant (tasks.segments), the label is read by scoring
every label's full token sequence after the chat template's model turn, which is prefilled with
"Label:" (the cue the worked examples use), and normalising over the labels. Without the prefill
an instruction-tuned model often replies with something else first ("Okay, I'm ready", or another
"Text:" line), and the label probabilities would mean nothing. `label_mass` records how much
probability the labels get at all, so a reading that still misses can be flagged. No sampling:
the same weights and prompt give the same numbers.

Measured per item:
- the label distribution, its margin, and the probability mass that falls on the labels at all
- the direct test: the label with the data blanked
- the four perturbation probes (tasks.PROBES), where they apply
- attribution share per span: gradient x input at the embeddings of log p(label), summed
  over each span's tokens. Approximate, and only supporting evidence.
- top sparse-autoencoder features per span (max activation over the span's tokens), as
  indices: labels are never stored in a trace (labels.py fetches them for display)
- watchlist features, on the researcher's own text only (persona, instruction, examples, data;
  never the tool's closing label line or the chat template): activation, and the label shift when
  the feature is ablated there (its decoder contribution subtracted at those positions, the SAE
  error term kept)
and, over the whole run, the fraction of variance the SAE reconstruction explains at the hook.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata, resources
from typing import Any, Callable, Optional

import torch

from .models import ALL_PROBES, Feature, ItemTrace, Probe, Shadow, Task, Trace, WatchFeature
from .tasks import prompt_text, segments, task_sha256, variants_for

DEFAULT_SHADOW = "google/gemma-3-4b-it"
# Shadow model -> (SAE Lens release, SAE id). Residual-stream SAEs with Neuronpedia labels.
KNOWN_SAES = {
    "google/gemma-3-4b-it": ("gemma-scope-2-4b-it-res", "layer_17_width_16k_l0_medium"),
    "google/gemma-3-1b-it": ("gemma-scope-2-1b-it-res", "layer_13_width_16k_l0_medium"),
}
TOP_K = 8
ANSWER_PREFILL = "Label:"
RESEARCHER_SPANS = ("persona", "instruction", "examples", "data")  # "options" is the tool's own wording

Progress = Callable[[str], None]


def _device(device: Optional[str]) -> str:
    if device:
        return device
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _versions() -> dict[str, str]:
    out = {}
    for lib in ("torch", "transformer-lens", "sae-lens", "transformers"):
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = ""
    return out


def tvd(p: dict[str, float], q: dict[str, float]) -> float:
    """Total variation distance between two label distributions."""
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def load_watchlist(model: str) -> list[dict[str, Any]]:
    """The validated watchlist for a shadow model's SAE: [{index, group, fires_above}], empty if none."""
    data = json.loads(resources.files("neural_research_transparency").joinpath("watchlist.json").read_text("utf-8"))
    return data.get("saes", {}).get(model, {}).get("features", [])


# ----------------------------------------------------------------------------- runner
@dataclass
class Encoded:
    ids: torch.Tensor  # [P] prompt token ids, chat template applied
    span: list[Optional[str]]  # span type per token; None for template tokens and BOS


class Runner:
    def __init__(self, model: str = DEFAULT_SHADOW, sae_release: Optional[str] = None, sae_id: Optional[str] = None,
                 device: Optional[str] = None, progress: Progress = lambda m: None):
        from sae_lens import SAE
        from transformer_lens.model_bridge import TransformerBridge

        if (sae_release is None) != (sae_id is None):
            raise ValueError("Give both --sae-release and --sae-id, or neither.")
        if sae_release is None:
            if model not in KNOWN_SAES:
                raise ValueError(f"No default SAE for {model}; pass --sae-release and --sae-id. "
                                 f"Defaults exist for: {', '.join(KNOWN_SAES)}")
            sae_release, sae_id = KNOWN_SAES[model]
        self.device = _device(device)
        torch.manual_seed(0)
        progress(f"Loading {model} on {self.device}")
        self.model = TransformerBridge.boot_transformers(model, device=self.device, dtype=torch.float32)
        # Gradients are taken with respect to the embedding activations only, never the weights:
        # weight gradients for a 4B model in float32 would add about 16 GB per backward pass.
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.tok = self.model.tokenizer
        progress(f"Loading SAE {sae_release}/{sae_id}")
        self.sae = SAE.from_pretrained(sae_release, sae_id, device=self.device)
        meta = self.sae.cfg.metadata
        self.hook = meta.hook_name
        self.shadow = Shadow(model=model, sae_release=sae_release, sae_id=sae_id, hook=self.hook,
                             neuronpedia=meta.neuronpedia_id or "", device=self.device, dtype="float32", seed=0,
                             libraries=_versions())
        self._fve_num = 0.0
        self._fve_den = 0.0

    # --- prompts
    def encode(self, segs: list[tuple[str, str]]) -> Encoded:
        content = prompt_text(segs)
        full = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                            add_generation_prompt=True) + ANSWER_PREFILL
        start = full.index(content)
        bounds, pos = [], start
        for kind, text in segs:
            bounds.append((pos, pos + len(text), kind))
            pos += len(text)
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        span: list[Optional[str]] = []
        for a, b in enc["offset_mapping"]:
            mid = (a + b) / 2 if b > a else -1
            span.append(next((k for lo, hi, k in bounds if lo <= mid < hi), None))
        return Encoded(torch.tensor(enc["input_ids"], device=self.device), span)

    def _forms(self, labels: tuple[str, ...]) -> list[tuple[str, list[int]]]:
        """Each label as written and capitalised, after the prefill's space: the forms a reply can take."""
        out = []
        for lab in labels:
            for form in dict.fromkeys([" " + lab, " " + lab[:1].upper() + lab[1:]]):
                out.append((lab, self.tok(form, add_special_tokens=False)["input_ids"]))
        return out

    def _batch(self, enc: Encoded, forms: list[tuple[str, list[int]]]):
        P = len(enc.ids)
        L = max(len(f) for _, f in forms)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.full((len(forms), P + L), pad, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(ids)
        for r, (_, f) in enumerate(forms):
            ids[r, :P] = enc.ids
            ids[r, P:P + len(f)] = torch.tensor(f, device=self.device)
            mask[r, :P + len(f)] = 1
        return ids, mask

    def _scores(self, logits: torch.Tensor, P: int, forms, labels) -> torch.Tensor:
        """Log-probability of each label (logsumexp over its surface forms), as a [n_labels] tensor."""
        lp = logits.log_softmax(-1)
        per_form = []
        for r, (_, f) in enumerate(forms):
            per_form.append(sum(lp[r, P - 1 + j, t] for j, t in enumerate(f)))
        out = []
        for lab in labels:
            out.append(torch.logsumexp(torch.stack([s for (l, _), s in zip(forms, per_form) if l == lab]), 0))
        return torch.stack(out)

    def label_dist(self, enc: Encoded, labels: tuple[str, ...], hooks=()) -> tuple[dict[str, float], float]:
        """(label distribution normalised over the labels, total probability on the labels)."""
        forms = self._forms(labels)
        ids, mask = self._batch(enc, forms)
        with torch.no_grad():
            logits = self.model.run_with_hooks(ids, attention_mask=mask, prepend_bos=False, fwd_hooks=list(hooks))
            s = self._scores(logits, len(enc.ids), forms, labels)
        probs = s.softmax(0).tolist()
        return dict(zip(labels, probs)), float(s.exp().sum().clamp(max=1.0))

    # --- the original prompt: distribution, attribution, SAE features
    def original(self, enc: Encoded, labels: tuple[str, ...]):
        forms = self._forms(labels)
        ids, mask = self._batch(enc, forms)
        store: dict[str, torch.Tensor] = {}

        def keep_embed(act, hook):
            leaf = act.detach().requires_grad_(True)  # the only tensor the backward pass reaches back to
            store["embed"] = leaf
            return leaf

        def keep_resid(act, hook):
            store["resid"] = act.detach()
            return act

        logits = self.model.run_with_hooks(ids, attention_mask=mask, prepend_bos=False,
                                           fwd_hooks=[("hook_embed", keep_embed), (self.hook, keep_resid)])
        s = self._scores(logits, len(enc.ids), forms, labels)
        probs = s.softmax(0)
        top = int(probs.argmax())
        (s[top] - torch.logsumexp(s, 0)).backward()
        P = len(enc.ids)
        e = store["embed"]
        contrib = (e.grad[:, :P] * e[:, :P]).sum(-1).sum(0).abs().detach()  # summed over the batch rows
        totals: dict[str, float] = {}
        for i, kind in enumerate(enc.span):
            if kind is not None:
                totals[kind] = totals.get(kind, 0.0) + float(contrib[i])
        whole = sum(totals.values()) or 1.0
        attribution = {k: round(v / whole, 6) for k, v in totals.items()}

        x = store["resid"][0, :P]
        with torch.no_grad():
            f = self.sae.encode(x)
            xh = self.sae.decode(f)
        xs, xhs = x[1:], xh[1:]  # BOS left out: its norm is far outside the SAE's range
        self._fve_num += float(((xs - xhs) ** 2).sum())
        self._fve_den += float(((xs - xs.mean(0)) ** 2).sum())
        dist = dict(zip(labels, probs.detach().tolist()))
        mass = float(s.detach().exp().sum().clamp(max=1.0))
        del logits, s, probs, store, e, contrib
        return dist, mass, attribution, f

    def ablation_hook(self, index: int, positions: list[int]):
        """Subtract the feature's decoder contribution at the given prompt positions."""
        w = self.sae.W_dec[index]
        pos = torch.tensor(positions, device=self.device)

        def hook(act, hook):
            f = self.sae.encode(act[:, pos])
            act = act.clone()
            act[:, pos] -= f[..., index:index + 1] * w
            return act

        return (self.hook, hook)


def _probe(dist: dict[str, float], base: dict[str, float]) -> Probe:
    label = max(dist, key=dist.get)
    return Probe(label=label, probs={k: round(v, 6) for k, v in dist.items()}, shift=round(tvd(dist, base), 6),
                 flipped=label != max(base, key=base.get))


def record(task: Task, model: str = DEFAULT_SHADOW, sae_release: Optional[str] = None, sae_id: Optional[str] = None,
           device: Optional[str] = None, progress: Progress = lambda m: None) -> Trace:
    """Run the task through the shadow model and return its trace."""
    run = Runner(model, sae_release, sae_id, device, progress)
    watchlist = load_watchlist(model) if (sae_release is None or KNOWN_SAES.get(model) == (sae_release, sae_id)) else []
    items = []
    for n, item in enumerate(task.items, 1):
        progress(f"Item {item.id} ({n} of {len(task.items)})")
        enc = run.encode(segments(task, item, "original"))
        dist, mass, attribution, f = run.original(enc, task.labels)
        ordered = sorted(dist.values(), reverse=True)
        label = max(dist, key=dist.get)

        variants = variants_for(task, item)
        probes: dict[str, Optional[Probe]] = {p: None for p in ALL_PROBES}
        for v in variants[1:]:
            vd, _ = run.label_dist(run.encode(segments(task, item, v)), task.labels)
            if v == "data_blanked":
                blank = _probe(vd, dist)
            else:
                probes[v] = _probe(vd, dist)

        feats: dict[str, list[Feature]] = {}
        for kind in dict.fromkeys(k for k in enc.span if k):
            rows = [i for i, k in enumerate(enc.span) if k == kind]
            mx = f[rows].max(0).values
            vals, idx = mx.topk(TOP_K)
            feats[kind] = [Feature(int(i), round(float(v), 4)) for v, i in zip(vals, idx) if v > 0]

        watch = []
        own = [n for n, k in enumerate(enc.span) if k in RESEARCHER_SPANS]
        for w in watchlist:
            i = int(w["index"])
            col = f[own, i]
            act = float(col.max())
            where = enc.span[own[int(col.argmax())]]
            shift = 0.0
            if act > 0:
                ad, _ = run.label_dist(enc, task.labels, hooks=[run.ablation_hook(i, own)])
                shift = tvd(ad, dist)
            watch.append(WatchFeature(i, w["group"], "", round(act, 4), where, round(shift, 6),
                                      float(w.get("fires_above", 0.0))))

        del f, enc
        if run.device == "mps":
            torch.mps.empty_cache()
        items.append(ItemTrace(id=item.id, label=label, probs={k: round(v, 6) for k, v in dist.items()},
                               margin=round(ordered[0] - ordered[1], 6), label_mass=round(mass, 6),
                               attribution=attribution, features=feats, watch=watch, probes=probes, blank=blank))
    fve = 1.0 - run._fve_num / run._fve_den if run._fve_den else 0.0
    shadow = Shadow(**{**run.shadow.__dict__, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return Trace(task_id=task.task_id, task_sha256=task_sha256(task), shadow=shadow, sae_fve=round(fve, 6),
                 items=tuple(items))


# ----------------------------------------------------------------------------- watchlist check
KEEP_AUC = 0.9
KEEP_MIN_POSITIVE_FIRING = 4


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability that a positive sentence's activation exceeds a negative's (ties count half)."""
    pairs = [(p > n) + 0.5 * (p == n) for p in pos for n in neg]
    return sum(pairs) / len(pairs)


def keep(pos: list[float], neg: list[float]) -> bool:
    """The keep rule, fixed before any activation was read."""
    return auc(pos, neg) >= KEEP_AUC and sum(1 for p in pos if p > 0) >= KEEP_MIN_POSITIVE_FIRING


def check_watchlist(spec: dict[str, Any], device: Optional[str] = None, progress: Progress = lambda m: None) -> dict:
    """Each candidate feature's max activation on its positive and negative sentences (plain text
    with BOS, as the SAE was trained; BOS itself left out), its AUC, and whether it is kept."""
    run = Runner(spec["shadow"], device=device, progress=progress)
    out = []
    for f in spec["features"]:
        i = int(f["index"])
        acts = {}
        for side in ("positive", "negative"):
            vals = []
            for sentence in f[side]:
                ids = run.tok(sentence, return_tensors="pt").input_ids.to(run.device)  # adds BOS
                with torch.no_grad():
                    _, cache = run.model.run_with_cache(ids, prepend_bos=False, names_filter=lambda n: n == run.hook)
                    acts_i = run.sae.encode(cache[run.hook][0, 1:])[:, i]
                vals.append(round(float(acts_i.max()), 4))
            acts[side] = vals
        a = auc(acts["positive"], acts["negative"])
        out.append({"index": i, "group": f["group"], "positive": acts["positive"], "negative": acts["negative"],
                    "positive_firing": sum(1 for v in acts["positive"] if v > 0),
                    "negative_firing": sum(1 for v in acts["negative"] if v > 0),
                    "auc": round(a, 4), "kept": keep(acts["positive"], acts["negative"])})
        progress(f"feature {i}: AUC {a:.2f}, {'kept' if out[-1]['kept'] else 'dropped'}")
    return {"shadow": run.shadow.model, "sae": f"{run.shadow.sae_release}/{run.shadow.sae_id}",
            "rule": f"AUC >= {KEEP_AUC} and at least {KEEP_MIN_POSITIVE_FIRING} of 5 positive sentences fire",
            "libraries": run.shadow.libraries, "features": out}
