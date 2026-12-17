"""Fetch pinned weights, QA data and Wikipedia, then prepare E5 lookup and training."""

import argparse
from collections import Counter
import hashlib
import json
import os
import subprocess
import sys
import tarfile

from common import ASSETS, MODELS, RETRIEVER, ROOT, source_env

DATASETS = {
    "PeterJinGo/nq_hotpotqa_train": ("qa_raw", ["train.parquet", "test.parquet"]),
    "PeterJinGo/wiki-18-corpus": ("retrieval", ["wiki-18.jsonl.gz"]),
    "PeterJinGo/wiki-18-e5-index": ("retrieval", ["part_aa", "part_ab"]),
}
WEIGHTS = ["*.safetensors", "*.json", "*.txt", "*.jinja", "README.md", "LICENSE*", "USE_POLICY.md"]
INDEX_SHA = "69c98463fdb41fc08737d88513c597725f311c44f7ba6dca4b05d8c7c658d166"
CORPUS_SHA = "43d7d3f58d01d711d95b00b70584211eea639fa46802905a4b7e11cf0617752d"

PREFIX = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> "
    "first every time you get new information. After reasoning, if you find you lack "
    "some knowledge, you can call a search engine by <search> query </search> and it "
    "will return the top searched results between <information> and </information>. "
    "You can search as many times as you want. If you find no further external "
    "knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
    "without detailed illustrations. For example, <answer> Beijing </answer>. Question: "
)
EVAL_COUNTS = {
    "nq": 3610,
    "triviaqa": 11313,
    "popqa": 14267,
    "hotpotqa": 7405,
    "2wikimultihopqa": 12576,
    "musique": 2417,
    "bamboogle": 125,
}


def prepare_qa(assets):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for split in ("train", "test"):
        table = pq.ParquetFile(assets / "data/qa_raw" / f"{split}.parquet")
        raw = (row for batch in table.iter_batches(batch_size=1024) for row in batch.to_pylist())
        result, counts = [], Counter()
        for index, row in enumerate(raw):
            source = str(row["data_source"]).removeprefix("searchR1_")
            source = {"wikimultihopqa": "2wikimultihopqa"}.get(source, source)
            question = (row.get("question") or row["extra_info"]["question"]).strip()
            answers = row.get("golden_answers") or row["reward_model"]["ground_truth"]["target"]
            result.append(
                {
                    "question": question,
                    "golden_answers": answers,
                    "data_source": source,
                    "prompt": [{"role": "user", "content": PREFIX + question}],
                    "ability": "fact-reasoning",
                    "reward_model": {"style": "rule", "ground_truth": {"target": answers}},
                    "extra_info": {"split": split, "index": index, "question": question},
                }
            )
            counts[source] += 1
        expected = {"nq": 79168, "hotpotqa": 90447} if split == "train" else EVAL_COUNTS
        if counts != expected:
            raise ValueError(f"Unexpected {split} counts: {counts}; expected {expected}")
        target = assets / "data/qa"
        target.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(result), target / f"{split}.parquet")
        seen = Counter()
        smoke = []
        for row in result:
            source = row["data_source"]
            if seen[source] < (16 if split == "train" else 2):
                smoke.append(row)
                seen[source] += 1
        small = assets / "data/qa_smoke"
        small.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(smoke), small / f"{split}.parquet")
        print(split, dict(counts), flush=True)


def acquire(variants, dry):
    pins = json.loads((ROOT / "configs/assets.json").read_text())
    requests = [
        (repo, "model", WEIGHTS, ASSETS / "models" / repo.split("/")[-1])
        for repo in sorted({MODELS[variant] for variant in variants} | {RETRIEVER})
    ]
    requests.extend(
        (repo, "dataset", names, ASSETS / "data" / folder) for repo, (folder, names) in DATASETS.items()
    )
    for repo, kind, names, target in requests:
        print(f"{repo}@{pins[repo]} -> {target}", flush=True)
        if not dry:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo,
                repo_type=kind,
                revision=pins[repo],
                local_dir=target,
                allow_patterns=names,
                ignore_patterns=["original/*", "onnx/*", "openvino/*"],
            )


def assemble(target, size, expected, streams):
    """Hash during assembly. A failed or interrupted build never replaces an asset."""
    if target.exists():
        if target.stat().st_size != size:
            raise ValueError(f"Unexpected size of {target}. Move the file aside before rebuilding.")
        return
    tmp = target.with_name(f".{target.name}.{os.getpid()}.partial")
    digest = hashlib.sha256()
    try:
        with tmp.open("xb") as out:
            for stream in streams:
                while block := stream.read(8 << 20):
                    digest.update(block)
                    out.write(block)
        if tmp.stat().st_size != size or digest.hexdigest() != expected:
            raise ValueError(f"Size or SHA-256 mismatch building {target}")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def jsonl_member(path):
    # The upstream .gz file is a tar archive. Never extract archive-supplied paths.
    with tarfile.open(path, mode="r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.lower().endswith(".jsonl"):
                with tar.extractfile(member) as stream:
                    yield stream
                return
    raise ValueError(f"No JSONL corpus in {path}")


def parts(root):
    for name in ("part_aa", "part_ab"):
        with (root / name).open("rb") as stream:
            yield stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", choices=MODELS, nargs="+", help="Initial policies to download")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--frozen-only", action="store_true", help="Skip query-training vectors for VT-Search"
    )
    args = parser.parse_args()
    acquire(args.variants, args.dry_run)
    if args.dry_run:
        return
    root = ASSETS / "data/retrieval"
    index, corpus = root / "e5_Flat.index", root / "wiki-18.jsonl"
    assemble(index, 64559075373, INDEX_SHA, parts(root))
    assemble(corpus, 14393573105, CORPUS_SHA, jsonl_member(root / "wiki-18.jsonl.gz"))
    prepare_qa(ASSETS)
    if not args.frozen_only:
        vectors = root / "doc_vectors.f32"
        meta = root / "doc_vectors.f32.json"
        if not (meta.is_file() and vectors.is_file() and vectors.stat().st_size == 21015324 * 768 * 4):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bridge.eta.prepare_doc_vectors",
                    "--index-path",
                    str(index),
                    "--vector-path",
                    str(vectors),
                    "--corpus-path",
                    str(corpus),
                ],
                env=source_env(),
                check=True,
            )
    print(f"Ready under {ASSETS}")


if __name__ == "__main__":
    main()
