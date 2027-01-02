"""Put the app on a Hugging Face ZeroGPU Space (created private; make it public in its settings to share it). Uses HF_TOKEN from .env (write access to your own repos).

    python deploy_space.py setup    # once: the Space, the private index dataset and counters bucket, the mounts
    python deploy_space.py index    # upload the search index (after a rebuild)
    python deploy_space.py code     # upload the app; the Space rebuilds and restarts

Only the files listed here leave this machine, never the PDFs, .env or a key. The secrets (ANTHROPIC_API_KEY,
GEMINI_API_KEY, APP_ACCESS_CODE, HAIKU_SPEND_CAP_USD) are added by hand in the Space's settings.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys

import config

CODE = {p: p for p in ("space_app.py", "app.py", "agent.py", "answer.py", "calc.py", "config.py", "counters.py", "index.py",
                       "llm.py", "modal_gpu.py", "plain_text.py", "refs.py", "retrieve.py", "space_gradio.py", "templates.py", "verify.py", "wide.py",
                       "static/index.html", "static/gradio_client.js")}
CODE |= {"space/README.md": "README.md", "space/requirements.txt": "requirements.txt"}
SECRET_WORDS = ("KEY", "TOKEN", "CODE", "SECRET")


def connect():
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set: add it to .env")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    return api, f"{user}/icai-tutor", f"{user}/icai-tutor-index", f"{user}/icai-tutor-counters"


def index_files() -> list[str]:
    """What the app reads, relative to data/: chunks, references, BM25, and Chroma without old leftovers."""
    with sqlite3.connect(f"file:{(config.CHROMA_DIR / 'chroma.sqlite3').as_posix()}?mode=ro", uri=True) as db:
        live = [r[0] for r in db.execute("select s.id from segments s join collections c on c.id = s.collection "
                                         "where s.scope = 'VECTOR' and c.name like 'icai_%'")]
    chroma = [config.CHROMA_DIR / "chroma.sqlite3"] + [f for s in live for f in sorted((config.CHROMA_DIR / s).iterdir())]
    files = [config.CHUNKS_PATH, config.DATA_DIR / "refs.jsonl", config.DATA_DIR / "refs_index.json",
             config.INDEX_DIR / "bm25_study.pkl", *chroma]
    return [f.relative_to(config.DATA_DIR).as_posix() for f in files]


def check_no_secrets(paths) -> None:
    """Stop if a value from .env is in a file about to be uploaded."""
    from dotenv import dotenv_values

    env = dotenv_values(config.PROJECT_DIR / ".env")
    values = {k: v.encode() for k, v in env.items() if v and len(v) >= 6 and any(w in k for w in SECRET_WORDS)}
    for p in paths:
        data = p.read_bytes()
        for name, value in values.items():
            if value in data:
                sys.exit(f"{p} contains the value of {name}: nothing uploaded")


def upload(api, repo: str, kind: str, files: dict, message: str) -> None:
    from huggingface_hub import CommitOperationAdd

    # the index holds ICAI text, so it must stay private; the Space holds only code, and may be public to share the app
    if kind == "dataset" and not api.repo_info(repo, repo_type=kind).private:
        sys.exit(f"{repo} is not private: nothing uploaded")
    check_no_secrets(files)
    api.create_commit(repo, [CommitOperationAdd(target, str(p)) for p, target in files.items()], repo_type=kind,
                      commit_message=message)
    print(f"{len(files)} files uploaded to {kind} {repo}")


def setup(api, space: str, index: str, bucket: str) -> None:
    from huggingface_hub import Volume

    api.create_repo(space, repo_type="space", private=True, space_sdk="gradio", space_hardware="zero-a10g", exist_ok=True)
    api.create_repo(index, repo_type="dataset", private=True, exist_ok=True)
    api.create_bucket(bucket, private=True, exist_ok=True)
    present = {f.path for f in api.list_bucket_tree(bucket, recursive=True)}
    # both copies start with a counter file: a missing one stops all Haiku calls (llm._other_spent)
    seed = {"space/haiku_spend.json": {"usd": 0.0}, "space/gemini_usage.json": {"day": "", "calls": {}}}
    add = [(json.dumps(v).encode(), k) for k, v in seed.items() if k not in present]
    if add:
        api.batch_bucket_files(bucket, add=add)
    api.set_space_volumes(space, [Volume(type="dataset", source=index, mount_path="/icai-index", read_only=True),
                                  Volume(type="bucket", source=bucket, mount_path="/state")])
    print(f"{space}, {index} and {bucket} are ready (all private). Now run: index, code, and python counters.py")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("setup", "index", "code"):
        sys.exit(__doc__)
    api, space, index, bucket = connect()
    if sys.argv[1] == "setup":
        setup(api, space, index, bucket)
    elif sys.argv[1] == "index":
        upload(api, index, "dataset", {config.DATA_DIR / f: f for f in index_files()}, "Search index")
    else:
        upload(api, space, "space", {config.PROJECT_DIR / s: t for s, t in CODE.items()}, "App")


if __name__ == "__main__":
    main()
