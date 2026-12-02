#!/usr/bin/env python
"""
Run generate_thor.py once per FASTA record, pairing each with its structure,
then repair what the two scoring models reject.

generate_thor.py takes one backbone at a time: ProteinMPNN features describe a
single chain, so --structure and --fasta cannot be combined. This driver closes
that gap for a cluster run - give it a FASTA and a directory of structures named
after the record ids, and it runs each pair in turn, then writes the per-run
tables and figures plus one combined CSV.

    python generate_thor_structures.py \\
        --run_dir  RUN --fasta seqs.fasta --structure_dir structures/ \\
        --output_dir out/ --mpnn_dir /opt/ProteinMPNN --mpnn_weight 0.3 \\
        --repair top --repair_top 5 \\
        -- --replicates 10 --esm_filter_threshold 3.0

Anything after `--` is passed straight to generate_thor.py, so every flag that
script accepts is available without being restated here.

With --repair, each record's output goes through repair_variants.py as well,
which is the second half of what the Colab notebook does: rank the variants,
change the positions *both* models reject, then put the repaired sequences back
through ESM and the temperature predictor so they can be compared with their
parents. That needs the scoring probabilities, so generate_thor.py must have
been given --store_scoring_probs; a record missing them is reported rather than
silently left unrepaired.

A record whose run fails is reported and skipped; the remaining records still
run, and the exit status is non-zero if any failed.
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STRUCTURE_SUFFIXES = (".cif", ".pdb", ".mmcif", ".ent")

# repair_variants.py runs the same two models as the generator and names their
# flags identically, so it inherits them from the passthrough instead of having
# them restated: one place to set the device, the token budget and the OGT
# weights, and no way for the two halves to disagree.
REPAIR_INHERITS = {"--hf_model": 1, "--device": 1, "--batch_tokens": 1,
                   "--max_length": 1, "--gpu": 1, "--ogt_config": 1,
                   "--ogt_weights": 3, "--esm_bf16": 0, "--skip_ogt": 0}


def parse_fasta(path: Path) -> List[Tuple[str, str, Optional[float]]]:
    """(id, sequence, temperature) per record; temperature is the trailing number if any."""
    records: List[Tuple[str, str, Optional[float]]] = []
    header, chunks = None, []

    def flush():
        if header is None:
            return
        rid = header.split()[0]
        temp = None
        tail = header.split()
        if len(tail) > 1:
            try:
                temp = float(tail[-1])
            except ValueError:
                temp = None
        records.append((rid, "".join(chunks), temp))

    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                header, chunks = line[1:], []
            else:
                chunks.append(line.replace(" ", "").upper())
    flush()
    return records


def find_structure(structure_dir: Optional[Path], rid: str) -> Optional[Path]:
    """The structure file named after this record, whichever supported suffix it uses."""
    if structure_dir is None:
        return None
    for suffix in STRUCTURE_SUFFIXES:
        candidate = structure_dir / f"{rid}{suffix}"
        if candidate.exists():
            return candidate
    return None


def build_command(args, rid: str, seq: str, temp: Optional[float],
                  structure: Optional[Path], out_dir: Path, passthrough: List[str]) -> List[str]:
    cmd = [
        sys.executable, str(HERE / "generate_thor.py"),
        "--run_dir", str(args.run_dir),
        "--seq_id", rid,
        "--name", rid,
        "--output_dir", str(out_dir),
    ]
    # With --seq_source structure the chain's own sequence is used, which is what
    # you want when the model has unresolved residues the FASTA still lists.
    if not (structure and args.seq_source == "structure"):
        cmd += ["--sequence", seq]
    if temp is not None:
        cmd += ["--seq_temp", str(temp)]
    if structure:
        cmd += ["--structure", str(structure), "--mpnn_weight", str(args.mpnn_weight)]
        if args.mpnn_dir:
            cmd += ["--mpnn_dir", str(args.mpnn_dir)]
        if args.mpnn_chain:
            cmd += ["--mpnn_chain", args.mpnn_chain]
    return cmd + passthrough


def inherited(passthrough: List[str]) -> List[str]:
    """The flags repair_variants.py shares with generate_thor.py, exactly as given."""
    out, i = [], 0
    while i < len(passthrough):
        token = passthrough[i]
        name = token.split("=", 1)[0]
        if name not in REPAIR_INHERITS:
            i += 1
            continue
        if "=" in token:                       # --device=cuda, one token
            out.append(token)
            i += 1
        else:
            n = REPAIR_INHERITS[name]
            out.extend(passthrough[i:i + 1 + n])
            i += 1 + n
    return out


def repair_command(args, out_dir: Path, passthrough: List[str]) -> List[str]:
    return [
        sys.executable, str(HERE / "repair_variants.py"), str(out_dir),
        "--scope", "all" if args.repair == "all" else "top",
        "--top", str(args.repair_top),
        "--mode", args.repair_mode,
        "--tradeoff", str(args.tradeoff),
        "--bad_llr", str(args.bad_llr),
        "--implausible_percentile", str(args.implausible_percentile),
    ] + inherited(passthrough)


def combine_repairs(output_dir: Path, ids: List[str]) -> Optional[Path]:
    """One table of every position any repair changed, with the record beside it."""
    rows: List[Dict[str, str]] = []
    fields: List[str] = []
    for rid in ids:
        path = output_dir / rid / f"{rid}_repairs.csv"
        if not path.is_file():
            continue
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                for key in row:
                    if key not in fields:
                        fields.append(key)
                rows.append({"record": rid, **row})
    if not rows:
        return None
    combined = output_dir / "all_repairs.csv"
    with open(combined, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["record"] + fields)
        writer.writeheader()
        writer.writerows(rows)
    return combined


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # Passthrough flags must not be swallowed by a prefix match on ours.
        allow_abbrev=False,
    )
    parser.add_argument("--run_dir", required=True, help="Trained run directory (config.yaml + weights/)")
    parser.add_argument("--fasta", required=True, type=Path, help="Input sequences")
    parser.add_argument("--structure_dir", type=Path, default=None,
                        help=f"Directory of structures named <record_id>{{{','.join(STRUCTURE_SUFFIXES)}}}")
    parser.add_argument("--output_dir", required=True, type=Path,
                        help="Results root; each record gets a subdirectory")
    parser.add_argument("--mpnn_dir", default=None, help="ProteinMPNN checkout")
    parser.add_argument("--mpnn_weight", type=float, default=0.3,
                        help="Blend weight for structure features (0 = pure ESM)")
    parser.add_argument("--mpnn_chain", default=None, help="Chain to use in every structure")
    parser.add_argument("--seq_source", choices=["fasta", "structure"], default="fasta",
                        help="Which sequence to generate from when a structure is present. "
                             "'fasta' fails loudly if the two disagree; 'structure' uses the "
                             "resolved chain")
    parser.add_argument("--require_structure", action="store_true",
                        help="Fail a record that has no structure instead of running it ESM-only")
    parser.add_argument("--only", nargs="+", default=None, help="Restrict to these record ids")
    parser.add_argument("--no_summary", action="store_true", help="Skip the tables and figures")
    parser.add_argument("--zip", dest="zip", action="store_true",
                        help="Zip the output directory when done, for downloading")
    parser.add_argument("--dry_run", action="store_true", help="Print the commands and stop")

    r = parser.add_argument_group(
        "repair (the second half of the Colab notebook; costs about one scoring "
        "pass per repaired sequence)")
    r.add_argument("--repair", choices=["none", "top", "all"], default="none",
                   help="Which variants of each record to repair (default: none)")
    r.add_argument("--repair_top", type=int, default=5,
                   help="How many per record, for --repair top (default: 5)")
    r.add_argument("--repair_mode", choices=["model_best", "wildtype"], default="model_best",
                   help="What to put at a rejected position (default: model_best, which "
                        "has the wildtype among its candidates)")
    r.add_argument("--tradeoff", type=float, default=0.5,
                   help="Temperature against plausibility, for choosing what to repair")
    r.add_argument("--bad_llr", type=float, default=-2.0,
                   help="Nats below the wildtype residue before a substitution counts as bad")
    r.add_argument("--implausible_percentile", type=float, default=5.0,
                   help="Percentile of the wildtype's own residues that sets the floor")
    args, passthrough = parser.parse_known_args()
    # argparse leaves the separator in when it appears before unknown args.
    passthrough = [a for a in passthrough if a != "--"]

    records = parse_fasta(args.fasta)
    if args.only:
        wanted = set(args.only)
        missing = wanted - {r[0] for r in records}
        if missing:
            parser.error(f"--only names ids not in {args.fasta}: {sorted(missing)}")
        records = [r for r in records if r[0] in wanted]
    if not records:
        parser.error(f"No sequences in {args.fasta}")

    print(f"[info] {len(records)} record(s) from {args.fasta}")
    if args.structure_dir and not args.structure_dir.is_dir():
        parser.error(f"--structure_dir is not a directory: {args.structure_dir}")

    ok, failed, skipped = [], [], []
    repaired, unrepaired = [], []
    for n, (rid, seq, temp) in enumerate(records, 1):
        structure = find_structure(args.structure_dir, rid)
        where = structure.name if structure else "no structure"
        print(f"\n[{n}/{len(records)}] {rid}  ({len(seq)} aa, {where})", flush=True)

        if structure is None and args.structure_dir:
            if args.require_structure:
                print(f"[fail] {rid}: no structure in {args.structure_dir} "
                      f"(expected {rid}{STRUCTURE_SUFFIXES[0]})")
                failed.append(rid)
                continue
            print(f"[warn] {rid}: no structure found; running ESM-only")

        out_dir = args.output_dir / rid
        cmd = build_command(args, rid, seq, temp, structure, out_dir, passthrough)
        if args.dry_run:
            print("  " + " ".join(cmd))
            if args.repair != "none":
                print("  " + " ".join(repair_command(args, out_dir, passthrough)))
            skipped.append(rid)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        # Inherit stdout/stderr so progress reaches the SLURM log as it happens.
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"[fail] {rid}: generate_thor.py exited {result.returncode}", flush=True)
            failed.append(rid)
            continue
        ok.append(rid)

        if args.repair == "none":
            continue
        # A repair ranks the variants first, which needs the probabilities the
        # scoring used. Say so plainly rather than letting repair_variants.py
        # fail on a missing file halfway through a long job.
        if not (out_dir / f"{rid}_scoring_probs.jsonl").is_file():
            print(f"[warn] {rid}: no {rid}_scoring_probs.jsonl, so nothing to repair "
                  f"against - pass --store_scoring_probs to generate_thor.py", flush=True)
            unrepaired.append(rid)
            continue
        print(f"[info] {rid}: repairing ({args.repair}, {args.repair_mode})", flush=True)
        if subprocess.run(repair_command(args, out_dir, passthrough)).returncode == 0:
            repaired.append(rid)
        else:
            # The generation is still good, so this is not a failed record.
            print(f"[warn] {rid}: repair_variants.py failed; the variants are "
                  f"unaffected", flush=True)
            unrepaired.append(rid)

    print(f"\n[info] done: {len(ok)} ok, {len(failed)} failed, {len(skipped)} skipped")
    if args.repair != "none" and not args.dry_run:
        print(f"[info] repaired: {len(repaired)} record(s)"
              + (f", {len(unrepaired)} not repaired" if unrepaired else ""))
    if failed:
        print(f"[info] failed ids: {', '.join(failed)}")

    if ok and not args.no_summary:
        from summarise_variants import summarise
        fastas = [args.output_dir / rid / f"{rid}_variants.fasta" for rid in ok]
        fastas = [f for f in fastas if f.exists()]
        if fastas:
            print()
            summarise(fastas, combined_path=args.output_dir / "all_variants.csv")

    if repaired:
        combined = combine_repairs(args.output_dir, repaired)
        if combined:
            print(f"[ok] every repaired position -> {combined}")

    if args.zip and not args.dry_run:
        archive = shutil.make_archive(str(args.output_dir), "zip",
                                      root_dir=str(args.output_dir.parent),
                                      base_dir=args.output_dir.name)
        print(f"[ok] zipped -> {archive}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
