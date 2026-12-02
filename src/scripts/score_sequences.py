#!/usr/bin/env python
"""
Score a FASTA of variants that already exist - no generator involved.

This is the scoring half of `generate_thor.py` applied to sequences someone
else made: ESM-1v per-position probabilities, ProteinMPNN backbone
probabilities from each wildtype's structure, the OGT ensemble's predicted
temperature, and then the ranking of `variant_ranking.py`.

The input FASTA holds several unrelated wildtypes and their variants, so the
work is organised by **family**: one wildtype, its structure, and every variant
built on it. The plausibility floors come from each family's own wildtype,
which is what lets families of different folds be compared at all - see
`variant_ranking.plausibility_floor`.

The run has two stages, because they cost very different amounts:

  score   ESM + ProteinMPNN + OGT. Minutes to hours on a GPU. Writes one
          self-contained THOR bundle per family, in the same layout
          `generate_thor.py` writes, so every existing tool - the Colab
          notebook, `repair_variants.py`, `variant_plots.py` - reads them.
  rank    Everything downstream of those probabilities: the scores, the unified
          table, the figures, and the sweep over scoring settings. Seconds, on
          a laptop, from the downloaded zip.

So the expensive stage runs once on the cluster and the settings get explored
afterwards:

    score_sequences.py sequences.fasta --structures Structures --out_dir runs/test
    score_sequences.py runs/test --stage rank --tradeoff 1.0
    score_sequences.py runs/test --stage rank --sweep_tradeoff 0,0.25,0.5,1,1.5,2

Input format. One record per sequence, fields separated by `|`:

    >IsPETase | wt | 25 | Active
    >IsPETase_119_ThermalGAN | var | 35.35 | Inactive

that is: label, `wt` or `var`, a reported temperature (whatever the sequence
came labelled with - carried through, never used in the scoring), and an
optional experimental outcome, used only in the evaluation tables. A variant
belongs to the wildtype whose label is the longest prefix of its own, so
`IsPETase_119_ThermalGAN` is a variant of `IsPETase`.
"""
import argparse
import csv
import datetime
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # src/
for _p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import variant_ranking as vr  # noqa: E402

AA20 = "ACDEFGHIKLMNPQRSTVWY"
WT_WORDS = {"wt", "wildtype", "wild-type", "parent"}
ACTIVITY_WORDS = {"active": "Active", "inactive": "Inactive"}

# The per-variant quantities worth checking against an experimental outcome.
# `score` is handled separately because it is the one that moves with the
# settings; these are fixed once the probabilities exist.
FIXED_METRICS = ["delta_T", "risk", "mean_llr", "esm_mean_llr", "mpnn_mean_llr",
                 "n_bad_both", "n_bad_one", "n_substitutions", "identity_to_wt",
                 "reported_temp", "esm_global_nll", "mpnn_global_nll"]

# The quantities that mean something for a sequence on its own, so a wildtype
# has them too. Everything else in FIXED_METRICS is measured against the
# wildtype and is zero or undefined for it by construction. `predicted_OGT` is
# comparable anywhere; the two likelihoods are comparable within a family,
# where every sequence is read against the same backbone and the same length.
ABSOLUTE_METRICS = ["predicted_OGT", "esm_global_nll", "mpnn_global_nll"]


# --------------------------------------------------------------------------
# Reading the input
# --------------------------------------------------------------------------
def _as_float(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def parse_fasta(path: Path) -> List[Dict]:
    """Records from the annotated FASTA described in the module docstring.

    Unrecognised fields are kept verbatim in `annotation` rather than guessed
    at, and a record carrying two different activity labels ends up with none:
    it cannot be scored against an outcome, and silently picking one of them
    would put a wrong answer into the evaluation table.
    """
    records: List[Dict] = []
    seq_parts: List[str] = []

    def flush():
        if records:
            records[-1]["seq"] = "".join(seq_parts).replace(" ", "").upper()

    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            seq_parts = []
            parts = [p.strip() for p in line[1:].split("|")]
            rec = {"label": parts[0], "kind": "variant", "reported_temp": None,
                   "activity": "", "annotation": "", "seq": ""}
            extras: List[str] = []
            for i, part in enumerate(parts[1:]):
                low = part.lower()
                if i == 0 and low in WT_WORDS:
                    rec["kind"] = "wt"
                    continue
                if i == 0 and low in ("var", "variant"):
                    continue
                if rec["reported_temp"] is None and _as_float(part) is not None:
                    rec["reported_temp"] = _as_float(part)
                    continue
                if low in ACTIVITY_WORDS:
                    new, seen = ACTIVITY_WORDS[low], rec["activity"]
                    if seen and seen != new:
                        extras.append(f"conflicting activity {seen}/{new}")
                        rec["activity"] = ""
                    elif not seen:
                        rec["activity"] = new
                    continue
                if part:
                    extras.append(part)
            rec["annotation"] = "; ".join(extras)
            records.append(rec)
        else:
            seq_parts.append(line)
    flush()

    if not records:
        raise ValueError(f"No sequences in {path}")
    bad = [r["label"] for r in records if set(r["seq"]) - set(AA20)]
    if bad:
        raise ValueError(
            f"{len(bad)} sequence(s) hold letters outside the 20-residue alphabet that ESM "
            f"and ProteinMPNN use, so their positions cannot be scored: "
            f"{', '.join(bad[:5])}{' ...' if len(bad) > 5 else ''}")
    return records


def group_families(records: Sequence[Dict]) -> Tuple[Dict[str, Dict], List[Dict]]:
    """Split the records into families, and report what could not be placed.

    A variant joins the wildtype whose label is the longest prefix of its own.
    Lengths are checked here because the scoring compares the two sequences
    position by position: an indel would shift every position after it and the
    whole substitution list would be about the wrong residues, so such variants
    are set aside rather than scored.
    """
    wts = [r for r in records if r["kind"] == "wt"]
    if not wts:
        raise ValueError("No record is marked `wt`, so there is nothing to compare variants to.")
    seen: Dict[str, Dict] = {}
    for w in wts:
        if w["label"] in seen:
            raise ValueError(f"Two wildtype records share the label {w['label']!r}.")
        seen[w["label"]] = w

    longest_first = sorted(seen, key=len, reverse=True)
    families = {w: {"wt": seen[w], "variants": []} for w in seen}
    skipped: List[Dict] = []
    for rec in records:
        if rec["kind"] == "wt":
            continue
        parent = next((w for w in longest_first if rec["label"].startswith(w + "_")), None)
        if parent is None:
            skipped.append({"label": rec["label"], "family": "",
                            "reason": "no wildtype label is a prefix of it"})
            continue
        wt_seq = families[parent]["wt"]["seq"]
        if len(rec["seq"]) != len(wt_seq):
            skipped.append({"label": rec["label"], "family": parent,
                            "reason": f"length {len(rec['seq'])} against a wildtype of "
                                      f"{len(wt_seq)}, so positions would not line up"})
            continue
        rec["family"] = parent
        families[parent]["variants"].append(rec)
    for name, fam in families.items():
        fam["wt"]["family"] = name
    empty = [n for n, f in families.items() if not f["variants"]]
    for n in empty:
        print(f"[warn] {n} has no variants of its own; it is kept as a reference only.")
    return families, skipped


def generator_of(label: str, family: str) -> str:
    """The part of a variant's label naming what made it.

    Labels run `<family>_<index>_<generator>`, so dropping the family and the
    index leaves the generator. Anything not following that pattern keeps its
    whole suffix, which groups the table better than "NA" would.
    """
    rest = label[len(family):].lstrip("_") if label.startswith(family) else label
    m = re.match(r"^(\d+)[_-](.+)$", rest)
    return m.group(2) if m else (rest or "NA")


# --------------------------------------------------------------------------
# The expensive stage: ESM, ProteinMPNN, OGT
# --------------------------------------------------------------------------
def esm_probabilities(records: Sequence[Dict], args) -> Dict[str, np.ndarray]:
    """Per-position ESM probabilities for every sequence, from one model load.

    Every family goes through together, which is the whole reason this is not a
    loop over `generate_thor.py` calls.
    """
    from types import SimpleNamespace

    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    import generate_thor as gt

    print(f"[info] Loading ESM ({args.hf_model})...")
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, do_lower_case=False)
    model = AutoModelForMaskedLM.from_pretrained(args.hf_model)
    if hasattr(model, "esm") and hasattr(model.esm, "contact_head"):
        model.esm.contact_head = None
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(device)
    print(f"[info] ESM on {device}; scoring {len(records)} sequence(s)...")

    esm_args = SimpleNamespace(max_length=args.max_length, batch_tokens=args.batch_tokens,
                               esm_bf16=args.esm_bf16)
    results = gt.run_esm(tokenizer, model,
                         [r["label"] for r in records],
                         [r["seq"] for r in records],
                         [None] * len(records), esm_args)

    probs = {r["label"]: np.asarray(results[r["label"]]["probs"], dtype=np.float32)
             for r in records}
    del model, tokenizer
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return probs


def structure_probabilities(families: Dict[str, Dict], args) -> Dict[str, Dict]:
    """ProteinMPNN probabilities per family, from `<structures>/<wildtype>.cif`.

    They are unconditional - they depend on the backbone, not on the sequence
    threaded through it - so one call per family covers its wildtype and all of
    its variants.

    A structure whose chain is not the wildtype sequence is refused rather than
    used: its positions would be offset and every ProteinMPNN verdict would be
    about the wrong residue. That family then scores on ESM alone, which the
    ranking already handles - at the cost of `n_bad_both` staying 0, since
    nothing can disagree with both models when there is only one.
    """
    out: Dict[str, Dict] = {}
    if args.skip_mpnn:
        print("[info] Skipping ProteinMPNN as requested; scoring on ESM alone.")
        return out
    if not args.structures:
        print("[warn] No --structures directory, so there is nothing for ProteinMPNN to read. "
              "Scoring on ESM alone.")
        return out

    import tempfile

    from data_processing.compute_mpnn_features import (compute_structure_probs, extract_chain,
                                                       list_chains, locate_proteinmpnn)

    locate_proteinmpnn(args.mpnn_dir)  # fail now, not after the first ten structures
    struct_dir = Path(args.structures)
    for name, fam in families.items():
        path = next((struct_dir / f"{name}{suf}" for suf in (".cif", ".pdb", ".mmcif", ".ent")
                     if (struct_dir / f"{name}{suf}").exists()), None)
        if path is None:
            print(f"[warn] No structure for {name} in {struct_dir}; it scores on ESM alone.")
            continue
        chains = list_chains(str(path))
        if not chains:
            print(f"[warn] {path.name} has no chain with CA atoms; {name} scores on ESM alone.")
            continue
        chain_id = args.mpnn_chain or chains[0]
        if chain_id not in chains:
            print(f"[warn] Chain {chain_id!r} is not in {path.name} (found {chains}); "
                  f"{name} scores on ESM alone.")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            struct_seq, _ = extract_chain(str(path), chain_id, Path(tmp) / "chain.pdb")
        wt_seq = fam["wt"]["seq"]
        if struct_seq != wt_seq:
            where = (f"lengths differ: structure {len(struct_seq)}, wildtype {len(wt_seq)}"
                     if len(struct_seq) != len(wt_seq) else
                     "first mismatch at position %d" %
                     (next(i for i, (a, b) in enumerate(zip(struct_seq, wt_seq)) if a != b) + 1))
            print(f"[warn] {path.name} chain {chain_id} is not the {name} sequence ({where}), "
                  f"so its positions would not line up; {name} scores on ESM alone.")
            continue
        print(f"[info] ProteinMPNN on {path.name} chain {chain_id} ({len(struct_seq)} residues)...")
        probs, _ = compute_structure_probs(
            str(path), chain_id, args.mpnn_dir,
            model_name=args.mpnn_model, use_soluble_model=args.mpnn_soluble,
            backbone_noise=args.mpnn_backbone_noise, seed=args.mpnn_seed)
        out[name] = {"probs": np.asarray(probs, dtype=np.float32), "chain": chain_id,
                     "structure": str(path)}
    return out


def predict_temperatures(records: Sequence[Dict], args):
    """Predicted OGT for every sequence, from one load of the ensemble."""
    if args.skip_ogt:
        print("[info] Skipping the temperature predictor as requested; delta_T stays empty "
              "and the ranking falls back to the models alone.")
        return
    import generate_thor as gt
    print(f"[info] Predicting OGT for {len(records)} sequence(s)...")
    gt.predict_ogt_for_records(list(records), args.ogt_config, args.ogt_weights,
                               args.ogt_batch_size, args.ogt_max_len)


# --------------------------------------------------------------------------
# Writing one THOR bundle per family
# --------------------------------------------------------------------------
def _fmt(value) -> str:
    f = _as_float(value)
    return "NA" if f is None or math.isinf(f) else f"{f:.4f}"


def mean_nll(seq: str, probs: Optional[np.ndarray], wt_seq: Optional[str]):
    """Mean negative log-likelihood over all positions, and over substituted ones.

    A local copy of `generate_thor.compute_esm_nll`, so that reading a bundle
    back does not drag in TensorFlow and Torch. It needs nothing of ESM beyond
    the AA20 column order, so the ProteinMPNN backbone distribution goes
    through it unchanged - there `probs` is the same matrix for every sequence
    in the family, which is what makes the result comparable across them.

    The first number is absolute: it describes the sequence on its own, so a
    wildtype has one too. The second needs a wildtype to compare against.
    """
    if probs is None:
        return None, None
    idx = {a: i for i, a in enumerate(AA20)}
    all_lp, sub_lp = [], []
    for i in range(min(len(seq), probs.shape[0])):
        j = idx.get(seq[i])
        if j is None:
            continue
        lp = math.log(max(float(probs[i, j]), 1e-9))
        all_lp.append(lp)
        if wt_seq is not None and i < len(wt_seq) and wt_seq[i] != seq[i]:
            sub_lp.append(lp)
    return (-float(np.mean(all_lp)) if all_lp else None,
            -float(np.mean(sub_lp)) if sub_lp else None)


def identity_to(seq: str, wt_seq: str) -> Optional[float]:
    if not wt_seq:
        return None
    return 100.0 * sum(1 for a, b in zip(seq, wt_seq) if a == b) / len(wt_seq)


def write_family_bundle(out_dir: Path, name: str, fam: Dict, esm: Dict[str, np.ndarray],
                        mpnn: Optional[Dict]) -> List[Path]:
    """The FASTA and the probabilities, in the layout `generate_thor.py` writes.

    Anything that reads a THOR output directory reads one of these unchanged -
    the Colab notebook, `variant_ranking.py`, `repair_variants.py`. The input's
    own annotations ride along in the header, so the ranking stage needs
    nothing but this directory.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    wt = fam["wt"]
    wt_seq = wt["seq"]
    fasta_path = out_dir / f"{name}_variants.fasta"

    with open(fasta_path, "w") as fh:
        for rec in [wt] + list(fam["variants"]):
            is_wt = rec is wt
            probs = esm.get(rec["label"])
            global_nll, sub_nll = mean_nll(rec["seq"], probs, None if is_wt else wt_seq)
            # The same reading against the backbone, which the wildtype also
            # gets: within a family it is the one plausibility number that puts
            # the wildtype and its variants on a single axis.
            mpnn_nll, _ = mean_nll(rec["seq"], None if mpnn is None else mpnn["probs"], None)
            header = [
                rec["label"],
                f"type={'wt' if is_wt else 'variant'}",
                f"predicted_OGT={_fmt(rec.get('ogt'))}",
                f"ESM_global_nll={_fmt(global_nll)}",
                f"ESM_sub_nll={_fmt(sub_nll)}",
                f"MPNN_global_nll={_fmt(mpnn_nll)}",
                f"Identity_to_WT(%)={_fmt(identity_to(rec['seq'], wt_seq))}",
                f"family={name}",
                f"generator={'NA' if is_wt else generator_of(rec['label'], name)}",
                f"reported_temp={_fmt(rec.get('reported_temp'))}",
                f"activity={rec.get('activity') or 'NA'}",
            ]
            if rec.get("annotation"):
                header.append(f"annotation={rec['annotation']}")
            fh.write(">" + " | ".join(header) + "\n" + rec["seq"] + "\n")

    probs_path = out_dir / f"{name}_scoring_probs.jsonl"

    def trim(p, length):
        return [[round(float(v), 6) for v in row] for row in np.asarray(p)[:length]]

    with open(probs_path, "w") as fh:
        if mpnn is not None:
            fh.write(json.dumps({"Scoring_Model": "proteinmpnn",
                                 "label": f"structure_chain_{mpnn['chain']}",
                                 "aa_order": AA20,
                                 "probs": trim(mpnn["probs"], len(mpnn["probs"]))}) + "\n")
        for rec in [wt] + list(fam["variants"]):
            probs = esm.get(rec["label"])
            if probs is None:
                continue
            fh.write(json.dumps({"Scoring_Model": "esm", "label": rec["label"],
                                 "kind": "wt" if rec is wt else "variant",
                                 "aa_order": AA20,
                                 "probs": trim(probs, len(rec["seq"]))}) + "\n")
    return [fasta_path, probs_path]


def load_family_bundles(root: Path) -> Dict[str, Dict]:
    """Read back what the score stage wrote, one family per directory."""
    fam_root = root / "families"
    if not fam_root.is_dir():
        raise FileNotFoundError(
            f"No families/ directory under {root}. Point --stage rank at the output "
            f"directory of a previous score run, or run --stage all on a FASTA.")
    out: Dict[str, Dict] = {}
    for d in sorted(p for p in fam_root.iterdir() if p.is_dir()):
        records, wt, esm, mpnn, delta_t, fasta = vr.load_bundle(d)
        # Bundles written before MPNN_global_nll existed have the backbone
        # probabilities but not the number read off them, so fill it in here
        # rather than making anyone repeat the GPU pass for one column.
        if mpnn is not None:
            for rec in records:
                if not rec.get("MPNN_global_nll"):
                    rec["MPNN_global_nll"] = _fmt(mean_nll(rec["seq"], mpnn, None)[0])
        out[d.name] = {"dir": d, "records": records, "wt": wt, "esm": esm, "mpnn": mpnn,
                       "delta_t": delta_t, "fasta": fasta,
                       "by_label": {r["label"]: r for r in records}}
    if not out:
        raise FileNotFoundError(f"No family directories under {fam_root}")
    return out


# --------------------------------------------------------------------------
# The cheap stage: scoring, on one scale across every family
# --------------------------------------------------------------------------
def score_everything(bundles: Dict[str, Dict], settings: Dict) -> Tuple[List[Dict], List[Dict], float]:
    """Rank every family, then put all of them on one scale.

    The plausibility floors are per family by construction - they come from the
    family's own wildtype. The trade-off weight is not: with `lambda_scope=run`
    it is computed once from the spread of every variant in the file, so a score
    means the same thing in every family and the unified table can be sorted as
    a whole. With `lambda_scope=family` each family gets its own weight, which
    is the right choice for picking winners inside a family and the wrong one
    for comparing across.
    """
    kw = dict(bad_llr=settings["bad_llr"],
              implausible_percentile=settings["implausible_percentile"],
              softness=settings["softness"], use_delta_t=settings["use_delta_t"],
              use_esm=settings["use_esm"], use_mpnn=settings["use_mpnn"])

    all_metrics: List[Dict] = []
    all_rows: List[Dict] = []
    for name, b in bundles.items():
        metrics, rows = vr.rank(b["by_label"], b["wt"]["seq"], b["wt"]["label"],
                                b["esm"], b["mpnn"], b["delta_t"],
                                tradeoff=settings["tradeoff"], **kw)
        for d in metrics:
            d["family"] = name
        for r in rows:
            r["family"] = name
        all_metrics.extend(metrics)
        all_rows.extend(rows)

    if settings["lambda_scope"] == "run":
        lam = vr.score_metrics(all_metrics, tradeoff=settings["tradeoff"],
                               penalty_per_risk=settings["penalty_per_risk"])
    else:
        lam = float("nan")  # each family kept the weight its own spread gave it

    all_metrics.sort(key=lambda d: d["score"], reverse=True)
    for i, d in enumerate(all_metrics, 1):
        d["rank_overall"] = i
    for name in bundles:
        fam = [d for d in all_metrics if d["family"] == name]
        fam.sort(key=lambda d: d["score"], reverse=True)
        for i, d in enumerate(fam, 1):
            d["rank"] = i          # the column `variant_ranking` already writes
            d["rank_in_family"] = i
    return all_metrics, all_rows, lam


def _round(value, places: int = 4):
    f = _as_float(value)
    return None if f is None else round(f, places)


def sequence_table(bundles: Dict[str, Dict], metrics: Sequence[Dict]) -> List[Dict]:
    """One row per sequence, wildtypes included: the overview table.

    Everything the input said about a sequence sits beside everything the
    scoring made of it, so this one file answers most questions without
    opening a family.
    """
    by_label = {d["label"]: d for d in metrics}
    rows: List[Dict] = []
    for name, b in bundles.items():
        for rec in b["records"]:
            is_wt = rec["label"] == b["wt"]["label"]
            d = by_label.get(rec["label"], {})
            rows.append({
                "family": name,
                "label": rec["label"],
                "is_wildtype": is_wt,
                "generator": rec.get("generator", "NA"),
                "length": len(rec["seq"]),
                "activity": (rec.get("activity") or "NA"),
                "reported_temp": _as_float(rec.get("reported_temp")),
                "predicted_OGT": _as_float(rec.get("predicted_OGT")),
                "delta_T": 0.0 if is_wt else _round(d.get("delta_T")),
                "n_substitutions": 0 if is_wt else d.get("n_substitutions"),
                "identity_to_wt": _as_float(rec.get("Identity_to_WT(%)")),
                "esm_global_nll": _as_float(rec.get("ESM_global_nll")),
                "mpnn_global_nll": _as_float(rec.get("MPNN_global_nll")),
                "esm_mean_llr": _round(d.get("esm_mean_llr")),
                "mpnn_mean_llr": _round(d.get("mpnn_mean_llr")),
                "mean_llr": _round(d.get("mean_llr")),
                "n_bad_both": d.get("n_bad_both"),
                "n_bad_one": d.get("n_bad_one"),
                "count_weight": d.get("count_weight"),
                "risk": d.get("risk"),
                "penalty_per_risk": d.get("penalty_per_risk"),
                "score": d.get("score"),
                "rank_in_family": d.get("rank_in_family"),
                "rank_overall": d.get("rank_overall"),
                "worst_llr_substitution": d.get("worst_llr_substitution"),
                "least_plausible_substitution": d.get("least_plausible_substitution"),
                "esm_floor": d.get("esm_floor"),
                "mpnn_floor": d.get("mpnn_floor"),
                "annotation": rec.get("annotation", ""),
            })
    rows.sort(key=lambda r: (r["family"], not r["is_wildtype"],
                             r["rank_in_family"] if r["rank_in_family"] is not None else 0))
    return rows


def wildtype_table(seq_rows: Sequence[Dict]) -> List[Dict]:
    """The wildtypes on the axes that mean something without a wildtype to compare to.

    Most of what the scoring produces is measured against the wildtype -
    delta_T, both llrs, the bad-substitution counts, risk, identity - so for
    the wildtype itself they are zero or undefined by construction, and a
    wildtype row in `sequences.csv` is mostly blank. These three are not:
    `predicted_OGT` is comparable anywhere, and the two likelihoods are
    comparable within a family, where every sequence is the same length and is
    read against the same backbone.

    Beside each one is how many of the family's variants beat the wildtype on
    it, which is the question an absolute axis exists to answer: did the
    generator find anything the wildtype does not already do better?

    One trap this deliberately leaves out: any count of implausible positions.
    The plausibility floor is the Nth percentile of the wildtype's own
    residues, so the wildtype scores exactly N% of its positions implausible
    whatever its sequence, and the number says nothing.
    """
    rows = []
    for wt in [r for r in seq_rows if r["is_wildtype"]]:
        siblings = [r for r in seq_rows
                    if r["family"] == wt["family"] and not r["is_wildtype"]]
        row = {
            "family": wt["family"],
            "label": wt["label"],
            "length": wt["length"],
            "activity": wt["activity"],
            "reported_temp": wt["reported_temp"],
            "n_variants": len(siblings),
        }
        for metric in ABSOLUTE_METRICS:
            value = _as_float(wt.get(metric))
            row[metric] = value
            # The likelihoods are costs, so lower is better; the temperature is
            # a gain, so higher is.
            higher_is_better = metric == "predicted_OGT"
            beat = None
            if value is not None:
                others = [v for v in (_as_float(r.get(metric)) for r in siblings)
                          if v is not None]
                beat = sum(1 for v in others
                           if (v > value if higher_is_better else v < value))
            row[f"variants_beating_wt_{metric}"] = beat
        rows.append(row)
    rows.sort(key=lambda r: r["family"])
    return rows


def family_table(bundles: Dict[str, Dict], metrics: Sequence[Dict],
                 mpnn_info: Dict[str, Dict]) -> List[Dict]:
    """One row per family: how big it is, what it scored, and what it was judged on."""
    rows = []
    for name, b in bundles.items():
        fam = [d for d in metrics if d["family"] == name]
        acts = [r.get("activity", "NA") for r in b["records"] if r["label"] != b["wt"]["label"]]
        n_act = acts.count("Active")
        n_inact = acts.count("Inactive")
        scores = [d["score"] for d in fam]
        gains = [d["delta_T"] for d in fam if d["delta_T"] is not None]
        best = max(fam, key=lambda d: d["score"], default=None)
        rows.append({
            "family": name,
            "n_variants": len(fam),
            "wt_length": len(b["wt"]["seq"]),
            "wt_predicted_OGT": _as_float(b["wt"].get("predicted_OGT")),
            "n_active": n_act,
            "n_inactive": n_inact,
            "family_activity": ("Active" if n_act and not n_inact else
                                "Inactive" if n_inact and not n_act else
                                "Mixed" if n_act and n_inact else "NA"),
            "has_proteinmpnn": b["mpnn"] is not None,
            "structure": mpnn_info.get(name, {}).get("structure", ""),
            "chain": mpnn_info.get(name, {}).get("chain", ""),
            "esm_floor": fam[0]["esm_floor"] if fam else None,
            "mpnn_floor": fam[0]["mpnn_floor"] if fam else None,
            "median_delta_T": round(float(np.median(gains)), 3) if gains else None,
            "median_risk": round(float(np.median([d["risk"] for d in fam])), 3) if fam else None,
            "median_score": round(float(np.median(scores)), 3) if scores else None,
            "max_score": round(max(scores), 3) if scores else None,
            "median_n_bad_both": float(np.median([d["n_bad_both"] for d in fam])) if fam else None,
            "best_variant": best["label"] if best else "",
        })
    rows.sort(key=lambda r: r["family"])
    return rows


# --------------------------------------------------------------------------
# Checking the scores against the experimental outcome
# --------------------------------------------------------------------------
def _rankdata(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged, so the AUROC below handles equal scores."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def auroc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    """P(a random Active scores above a random Inactive), ties counting a half."""
    pos = [v for v in pos if v is not None and not math.isnan(v)]
    neg = [v for v in neg if v is not None and not math.isnan(v)]
    if not pos or not neg:
        return None
    r = _rankdata(np.asarray(list(pos) + list(neg), dtype=float))
    n1 = len(pos)
    u = float(r[:n1].sum()) - n1 * (n1 + 1) / 2.0
    return round(u / (n1 * len(neg)), 4)


def evaluate(seq_rows: Sequence[Dict], metric_names: Sequence[str],
             top_k: int = 10) -> List[Dict]:
    """How well each quantity separates the Active sequences from the Inactive.

    Two levels, and the difference between them matters more than any number in
    the table. `variant` pools every variant, which treats sequences from one
    family as independent observations - they are not, so a quantity that
    merely recognises the family will look predictive. `family` first takes the
    median within each family and compares families, which is the honest unit
    when an outcome is recorded per family. Read `family` first, and read
    `variant` only where a family holds both outcomes.
    """
    rows = [r for r in seq_rows if not r["is_wildtype"] and r["activity"] in ("Active", "Inactive")]
    if not rows:
        return []
    out: List[Dict] = []

    fam_activity: Dict[str, set] = {}
    for r in rows:
        fam_activity.setdefault(r["family"], set()).add(r["activity"])
    pure = {f: next(iter(a)) for f, a in fam_activity.items() if len(a) == 1}
    mixed = sorted(f for f, a in fam_activity.items() if len(a) > 1)

    for metric in metric_names:
        vals = {r["label"]: _as_float(r.get(metric)) for r in rows}
        pos = [vals[r["label"]] for r in rows if r["activity"] == "Active"]
        neg = [vals[r["label"]] for r in rows if r["activity"] == "Inactive"]
        out.append({
            "metric": metric, "level": "variant",
            "n_active": len([v for v in pos if v is not None]),
            "n_inactive": len([v for v in neg if v is not None]),
            "auroc_active_higher": auroc(pos, neg),
            "mean_active": _mean(pos), "mean_inactive": _mean(neg),
            "note": ("variants within a family are not independent"
                     + (f"; {len(mixed)} family/families hold both outcomes" if mixed else
                        "; every family holds one outcome only, so this number is "
                        "between-family and confounded")),
        })

        fam_med: Dict[str, float] = {}
        for f in pure:
            vs = [vals[r["label"]] for r in rows
                  if r["family"] == f and vals[r["label"]] is not None]
            if vs:
                fam_med[f] = float(np.median(vs))
        fpos = [v for f, v in fam_med.items() if pure[f] == "Active"]
        fneg = [v for f, v in fam_med.items() if pure[f] == "Inactive"]
        out.append({
            "metric": metric, "level": "family",
            "n_active": len(fpos), "n_inactive": len(fneg),
            "auroc_active_higher": auroc(fpos, fneg),
            "mean_active": _mean(fpos), "mean_inactive": _mean(fneg),
            "note": "median per family, families as the unit"
                    + (f"; {len(mixed)} mixed family/families left out" if mixed else ""),
        })

        # The one level the confound cannot reach: every comparison happens
        # inside a single family, between sequences that share a wildtype, a
        # backbone and a generator. It needs families that hold both outcomes,
        # so it is empty until the data has some - and one such family is worth
        # more here than all ten pure ones.
        pair_sum, pair_n, wpos, wneg = 0.0, 0, 0, 0
        for f in mixed:
            fr = [r for r in rows if r["family"] == f and vals[r["label"]] is not None]
            fpos_in = [vals[r["label"]] for r in fr if r["activity"] == "Active"]
            fneg_in = [vals[r["label"]] for r in fr if r["activity"] == "Inactive"]
            a = auroc(fpos_in, fneg_in)
            if a is None:
                continue
            # Weighted by comparable pairs, which is the stratified Mann-Whitney
            # statistic: a family contributing one pair should not outvote one
            # contributing twenty.
            pair_sum += a * len(fpos_in) * len(fneg_in)
            pair_n += len(fpos_in) * len(fneg_in)
            wpos += len(fpos_in)
            wneg += len(fneg_in)
        out.append({
            "metric": metric, "level": "within_family",
            "n_active": wpos, "n_inactive": wneg,
            "auroc_active_higher": round(pair_sum / pair_n, 4) if pair_n else None,
            "mean_active": None, "mean_inactive": None,
            "note": (f"{len(mixed)} family/families hold both outcomes; "
                     f"{pair_n} Active/Inactive pairs compared within their own family, "
                     "so the family is controlled for - trust this above the other two"
                     if pair_n else
                     "empty: no family holds both outcomes, so no comparison is free of "
                     "the family confound"),
        })

    scored = [r for r in rows if _as_float(r.get("score")) is not None]
    scored.sort(key=lambda r: r["score"], reverse=True)
    k = min(top_k, len(scored))
    if k:
        out.append({
            "metric": f"top{k}_by_score", "level": "variant",
            "n_active": sum(1 for r in scored[:k] if r["activity"] == "Active"),
            "n_inactive": sum(1 for r in scored[:k] if r["activity"] == "Inactive"),
            "auroc_active_higher": None,
            "mean_active": round(sum(1 for r in scored[:k] if r["activity"] == "Active") / k, 4),
            "mean_inactive": round(sum(1 for r in rows if r["activity"] == "Active") / len(rows), 4),
            "note": "mean_active is the Active share of the top k; mean_inactive is the "
                    "Active share of everything, for comparison",
        })
    return out


def _mean(values) -> Optional[float]:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return round(float(np.mean(vals)), 4) if vals else None


def sweep(bundles: Dict[str, Dict], base: Dict, grids: Dict[str, List[float]],
          top_k: int = 10) -> List[Dict]:
    """Re-score the run over a grid of settings and check each one.

    Only the cheap half of the pipeline repeats: the probabilities are fixed,
    so a whole grid costs seconds. This is the point of splitting the stages.
    """
    rows: List[Dict] = []
    combos = [(t, b, p) for t in grids["tradeoff"]
              for b in grids["bad_llr"] for p in grids["implausible_percentile"]]
    print(f"[info] Sweeping {len(combos)} setting combination(s)...")
    for tradeoff, bad_llr, pct in combos:
        settings = dict(base, tradeoff=tradeoff, bad_llr=bad_llr, implausible_percentile=pct)
        metrics, _, lam = score_everything(bundles, settings)
        seq_rows = sequence_table(bundles, metrics)
        ev = {(e["metric"], e["level"]): e for e in evaluate(seq_rows, ["score"], top_k=top_k)}
        var, fam = ev.get(("score", "variant"), {}), ev.get(("score", "family"), {})
        within = ev.get(("score", "within_family"), {})
        topk = next((e for e in evaluate(seq_rows, [], top_k=top_k)
                     if e["metric"].startswith("top")), {})
        rows.append({
            "tradeoff": tradeoff, "bad_llr": bad_llr, "implausible_percentile": pct,
            "penalty_per_risk": round(lam, 4) if not math.isnan(lam) else "per-family",
            "auroc_within_family": within.get("auroc_active_higher"),
            "auroc_variant": var.get("auroc_active_higher"),
            "auroc_family": fam.get("auroc_active_higher"),
            "mean_score_active": var.get("mean_active"),
            "mean_score_inactive": var.get("mean_inactive"),
            "topk": topk.get("metric", ""),
            "topk_active_frac": topk.get("mean_active"),
            "baseline_active_frac": topk.get("mean_inactive"),
        })
    return rows


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def draw_figures(bundles: Dict[str, Dict], metrics: Sequence[Dict], rows: Sequence[Dict],
                 out_root: Path, mode: str, bad_llr: float, top_k: int) -> int:
    """The scoring figures, per family and for the run.

    Drawing is optional on purpose: the container that runs the scoring need
    not have matplotlib, and a missing plotting library should not lose a GPU
    run's results.
    """
    if mode == "none":
        return 0
    try:
        import matplotlib
        matplotlib.use("Agg")
        import variant_plots as vplt
    except ImportError as exc:
        print(f"[warn] No figures: {exc}. Everything else is written; re-run "
              f"--stage rank where matplotlib is installed.")
        return 0

    written = 0
    rows_by_family: Dict[str, List[Dict]] = {}
    for r in rows:
        rows_by_family.setdefault(r["family"], []).append(r)

    for name, b in bundles.items():
        fam = [d for d in metrics if d["family"] == name]
        if not fam:
            continue
        fig_dir = b["dir"] / f"{name}_figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig = vplt.score_overview(fam, selected=[d["label"] for d in fam[:1]],
                                  label_prefix=f"{name}_")
        path = fig_dir / f"{name}_score_overview.png"
        fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
        _close(fig)
        written += 1
        if mode == "all":
            written += len(vplt.save_planes(
                rows_by_family.get(name, []), [d["label"] for d in fam], fig_dir,
                fam[0]["esm_floor"], fam[0]["mpnn_floor"], bad_llr=bad_llr, metrics=fam))

    # The run-level figure carries every family at once, so the labels are long
    # and there are many of them: abbreviate the family and name only a few.
    summary_dir = out_root / "summary" / "figures"
    summary_dir.mkdir(parents=True, exist_ok=True)
    compact = [dict(d, label=_short_label(d["label"], d["family"])) for d in metrics]
    fig = vplt.score_overview(compact,
                              selected=[d["label"] for d in compact[:top_k]],
                              label_prefix="", max_labels=4)
    path = summary_dir / "all_variants_overview.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    _close(fig)
    return written + 1


def _short_label(label: str, family: str) -> str:
    """The label with a long family name cut back, for plotting only."""
    if label.startswith(family) and len(family) > 8:
        return family[:6] + "~" + label[len(family):]
    return label


def _close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


# --------------------------------------------------------------------------
# Output plumbing
# --------------------------------------------------------------------------
def write_csv(path: Path, rows: Sequence[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def write_metadata(out_root: Path, args, extra: Dict):
    meta = {
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "git_commit": git_commit(),
        "argv": sys.argv,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    meta.update(extra)
    path = out_root / "run_metadata.json"
    path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return path


def make_zip(out_root: Path) -> Path:
    """Zip the output directory, beside it so the archive is not inside itself."""
    base = out_root.parent / out_root.name
    stale = Path(str(base) + ".zip")
    if stale.exists():
        stale.unlink()
    return Path(shutil.make_archive(str(base), "zip",
                                    root_dir=str(out_root.parent), base_dir=out_root.name))


def _grid(text: Optional[str], fallback: float) -> List[float]:
    if not text:
        return [fallback]
    return [float(v) for v in text.replace(",", " ").split()]


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def run_score_stage(args, out_root: Path) -> Dict[str, Dict]:
    records = parse_fasta(Path(args.input))
    families, skipped = group_families(records)
    kept = [r for r in records if r["kind"] == "wt" or "family" in r]
    print(f"[info] {len(families)} family/families, {len(kept) - len(families)} variant(s), "
          f"{len(skipped)} set aside.")
    for s in skipped:
        print(f"[warn] {s['label']}: {s['reason']}")
    conflicted = [r["label"] for r in kept if "conflicting activity" in r.get("annotation", "")]
    for label in conflicted:
        print(f"[warn] {label} carries two different activity labels; it is scored but left out "
              f"of the evaluation. Fix the header to include it.")

    mpnn_info = structure_probabilities(families, args)
    esm = esm_probabilities(kept, args)
    predict_temperatures(kept, args)

    fam_root = out_root / "families"
    for name, fam in families.items():
        info = mpnn_info.get(name)
        write_family_bundle(fam_root / name, name, fam, esm, info)
    print(f"[info] Wrote {len(families)} bundle(s) under {fam_root}")
    write_csv(out_root / "summary" / "skipped.csv", skipped)
    (out_root / "summary").mkdir(parents=True, exist_ok=True)
    (out_root / "summary" / "structures.json").write_text(
        json.dumps({k: {"structure": v["structure"], "chain": v["chain"]}
                    for k, v in mpnn_info.items()}, indent=2) + "\n")
    return mpnn_info


def run_rank_stage(args, out_root: Path) -> Dict:
    bundles = load_family_bundles(out_root)
    struct_file = out_root / "summary" / "structures.json"
    mpnn_info = json.loads(struct_file.read_text()) if struct_file.exists() else {}

    settings = dict(tradeoff=args.tradeoff, bad_llr=args.bad_llr,
                    implausible_percentile=args.implausible_percentile,
                    softness=args.softness, penalty_per_risk=args.penalty_per_risk,
                    lambda_scope=args.lambda_scope, use_delta_t=not args.no_delta_t,
                    use_esm=not args.no_esm, use_mpnn=not args.no_mpnn)
    metrics, rows, lam = score_everything(bundles, settings)

    # Per family, the same two CSVs any THOR run writes.
    for name, b in bundles.items():
        fam_metrics = [d for d in metrics if d["family"] == name]
        fam_rows = [r for r in rows if r["family"] == name]
        chosen = [d["label"] for d in fam_metrics[:max(0, args.top)]]
        vr.write_selection(b["dir"], name, b["wt"], b["by_label"], fam_metrics, fam_rows, chosen)

    summary = out_root / "summary"
    seq_rows = sequence_table(bundles, metrics)
    write_csv(summary / "sequences.csv", seq_rows)
    write_csv(summary / "ranking_all.csv", metrics)
    write_csv(summary / "substitutions_all.csv", rows)
    write_csv(summary / "families.csv", family_table(bundles, metrics, mpnn_info))
    write_csv(summary / "wildtypes.csv", wildtype_table(seq_rows))

    ev = evaluate(seq_rows, ["score"] + FIXED_METRICS, top_k=args.top_k)
    if ev:
        write_csv(summary / "evaluation.csv", ev)
    else:
        print("[info] No Active/Inactive labels in the input, so nothing to evaluate against.")

    sweep_rows: List[Dict] = []
    if args.sweep_tradeoff or args.sweep_bad_llr or args.sweep_percentile:
        grids = {"tradeoff": _grid(args.sweep_tradeoff, args.tradeoff),
                 "bad_llr": _grid(args.sweep_bad_llr, args.bad_llr),
                 "implausible_percentile": _grid(args.sweep_percentile,
                                                 args.implausible_percentile)}
        sweep_rows = sweep(bundles, settings, grids, top_k=args.top_k)
        write_csv(summary / "settings_sweep.csv", sweep_rows)

    n_figs = draw_figures(bundles, metrics, rows, out_root, args.figures, args.bad_llr, args.top_k)

    return {"bundles": bundles, "metrics": metrics, "sub_rows": rows, "seq_rows": seq_rows,
            "evaluation": ev, "sweep": sweep_rows, "penalty_per_risk": lam, "figures": n_figs}


def report(result: Dict, args):
    metrics, ev = result["metrics"], result["evaluation"]
    lam = result["penalty_per_risk"]
    print()
    print(f"Ranked {len(metrics)} variants across "
          f"{len({d['family'] for d in metrics})} families.")
    if not math.isnan(lam):
        print(f"{lam:.2f} degrees charged per unit of risk, from the whole run's spread "
              f"(tradeoff {args.tradeoff}).")
    print(f"\nTop {min(10, len(metrics))} overall:")
    for d in metrics[:10]:
        gain = "  n/a" if d["delta_T"] is None else f"{d['delta_T']:+5.1f}"
        print(f"  {d['rank_overall']:>3}. {d['label']:<34} score {d['score']:+7.2f}  "
              f"dT {gain}  bad: both {d['n_bad_both']:>2}, one {d['n_bad_one']:>2}")
    # Within-family first when the data allows it: it is the only level where
    # the comparison is not between families, so it answers the question the
    # other two only approximate.
    shown = False
    for level, unit in (("within_family", "inside the families that hold both outcomes"),
                        ("family", "families as the unit")):
        at = [e for e in ev if e["level"] == level and e["auroc_active_higher"] is not None]
        if not at:
            continue
        print(f"\nAgainst the experimental outcome, {unit} "
              f"({at[0]['n_active']} Active, {at[0]['n_inactive']} Inactive):")
        for e in sorted(at, key=lambda e: -abs(e["auroc_active_higher"] - 0.5))[:6]:
            print(f"  {e['metric']:<18} AUROC {e['auroc_active_higher']:.2f}")
        shown = True
    if shown:
        print("  (0.5 is no separation; below 0.5 means lower values go with Active)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path,
                   help="The annotated FASTA (--stage score/all), or a previous output "
                        "directory (--stage rank)")
    p.add_argument("--stage", choices=["all", "score", "rank"], default="all",
                   help="all: score then rank. score: the GPU half only. rank: re-score an "
                        "existing output directory with different settings (default: all)")
    p.add_argument("--structures", type=Path, default=None,
                   help="Directory of wildtype structures named <wildtype>.cif (or .pdb)")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Where to write (default: <input stem>_scored beside the input)")
    p.add_argument("--zip", dest="zip", action="store_true", default=True,
                   help="Zip the output directory when done (default)")
    p.add_argument("--no_zip", dest="zip", action="store_false")

    s = p.add_argument_group("scoring settings (cheap - re-run --stage rank to change)")
    s.add_argument("--tradeoff", type=float, default=vr.TRADEOFF,
                   help="How much of the run's temperature spread its risk spread is worth: "
                        "0 ranks on temperature alone, 1 weighs them equally")
    s.add_argument("--penalty_per_risk", type=float, default=None,
                   help="Fixed degrees per unit of risk, instead of --tradeoff")
    s.add_argument("--lambda_scope", choices=["run", "family"], default="run",
                   help="Draw the temperature/risk weight from the whole run, so scores compare "
                        "across families, or from each family on its own (default: run)")
    s.add_argument("--bad_llr", type=float, default=vr.BAD_LLR,
                   help="Log-likelihood ratio below which a substitution counts as bad")
    s.add_argument("--implausible_percentile", type=float, default=vr.IMPLAUSIBLE_PERCENTILE,
                   help="A substitution is also bad when a model finds it less likely than this "
                        "percentile of its own wildtype's residues")
    s.add_argument("--softness", type=float, default=vr.SOFTNESS)
    s.add_argument("--no_delta_t", action="store_true", help="Rank on the models alone")
    s.add_argument("--no_esm", action="store_true")
    s.add_argument("--no_mpnn", action="store_true")
    s.add_argument("--top", type=int, default=0,
                   help="Write a selected FASTA of this many variants per family (default: 0)")
    s.add_argument("--top_k", type=int, default=10,
                   help="Size of the top-k slice reported in the evaluation (default: 10)")

    w = p.add_argument_group("sweep: re-score over a grid and check each setting")
    w.add_argument("--sweep_tradeoff", default=None, help="e.g. 0,0.25,0.5,1,1.5,2")
    w.add_argument("--sweep_bad_llr", default=None,
                   help="e.g. --sweep_bad_llr=-1,-2,-3 - the = is needed, or argparse reads "
                        "the leading minus as another flag")
    w.add_argument("--sweep_percentile", default=None, help="e.g. 1,5,10")

    f = p.add_argument_group("figures")
    f.add_argument("--figures", choices=["none", "overview", "all"], default="overview",
                   help="overview: one per family plus one for the run. all: also one plane "
                        "per variant (default: overview)")

    e = p.add_argument_group("ESM")
    e.add_argument("--hf_model", default="facebook/esm1v_t33_650M_UR90S_1")
    e.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    e.add_argument("--batch_tokens", type=int, default=20000)
    e.add_argument("--max_length", type=int, default=1022)
    e.add_argument("--esm_bf16", action="store_true")
    e.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES")

    m = p.add_argument_group("ProteinMPNN")
    m.add_argument("--mpnn_dir", default="ProteinMPNN")
    m.add_argument("--mpnn_model", default="v_48_020")
    m.add_argument("--mpnn_chain", default=None,
                   help="Chain to use in every structure (default: the first with CA atoms)")
    m.add_argument("--mpnn_soluble", action="store_true")
    m.add_argument("--mpnn_backbone_noise", type=float, default=0.0)
    m.add_argument("--mpnn_seed", type=int, default=37)
    m.add_argument("--skip_mpnn", action="store_true")

    o = p.add_argument_group("temperature predictor")
    o.add_argument("--ogt_config", default="/ThermalGAN/config/Classifier/config_classifier1.yaml")
    o.add_argument("--ogt_weights", nargs=3, default=[
        "/ThermalGAN/weights/OGT/Model1/variables/variables",
        "/ThermalGAN/weights/OGT/Model2/variables/variables",
        "/ThermalGAN/weights/OGT/Model3/variables/variables"])
    o.add_argument("--ogt_batch_size", type=int, default=128)
    o.add_argument("--ogt_max_len", type=int, default=512)
    o.add_argument("--skip_ogt", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.stage == "rank":
        if not args.input.is_dir():
            raise SystemExit(f"--stage rank needs a previous output directory, not {args.input}")
        out_root = args.out_dir or args.input
        if out_root != args.input:
            shutil.copytree(args.input, out_root, dirs_exist_ok=True)
    else:
        print(args.input)
        print(f"type of input {type(args.input)}")
        print(f"Is it actualy a file? {args.input.is_file()}")
        if not args.input.is_file():
            raise SystemExit(f"No such FASTA: {args.input}")
        out_root = args.out_dir or args.input.parent / f"{args.input.stem}_scored"
        out_root.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "score"):
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        run_score_stage(args, out_root)
        if args.stage == "score":
            write_metadata(out_root, args, {"stage": "score"})
            print(f"\nBundles are in {out_root / 'families'}. Run --stage rank on "
                  f"{out_root} to score them.")
            if args.zip:
                print(f"Zipped: {make_zip(out_root)}")
            return 0

    result = run_rank_stage(args, out_root)
    write_metadata(out_root, args, {
        "stage": args.stage,
        "penalty_per_risk": None if math.isnan(result["penalty_per_risk"])
        else round(result["penalty_per_risk"], 4),
        "n_variants": len(result["metrics"]),
        "n_families": len({d["family"] for d in result["metrics"]}),
        "figures_written": result["figures"],
    })
    report(result, args)
    print(f"\nEverything is under {out_root}:")
    print(f"  summary/sequences.csv        one row per sequence, every family")
    print(f"  summary/ranking_all.csv      one row per variant, as the ranking sees it")
    print(f"  summary/families.csv         one row per family")
    print(f"  summary/wildtypes.csv        the wildtypes on the absolute axes, and "
          f"how many variants beat them")
    if result["evaluation"]:
        print(f"  summary/evaluation.csv       the scores against Active/Inactive")
    if result["sweep"]:
        print(f"  summary/settings_sweep.csv   {len(result['sweep'])} setting combination(s)")
    print(f"  families/<wildtype>/         a THOR bundle each: FASTA, probabilities, "
          f"ranking.csv, substitutions.csv")
    if args.zip:
        print(f"\nZipped: {make_zip(out_root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
