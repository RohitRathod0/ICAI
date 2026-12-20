"""Save fp16 copies of the embedding and reranker models under data/models/.

Inference already runs in fp16; loading fp16 weight files halves the memory that has to
be mapped at load time (the fp32 files are ~2.2 GB each), which matters on machines with
a small Windows paging file. config.py uses these copies automatically once they exist.

Usage:  python models.py export
Run once per model in a fresh process (this script does that for you).
"""
from __future__ import annotations

import subprocess
import sys

import config


def export_one(kind: str) -> None:
    import torch

    if kind == "embed":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(config.EMBED_MODEL_HUB, device="cpu",
                                    model_kwargs={"torch_dtype": torch.float16})
        model.save(str(config.EMBED_MODEL_LOCAL))
    else:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(config.RERANK_MODEL_HUB, device="cpu",
                             model_kwargs={"torch_dtype": torch.float16})
        model.save(str(config.RERANK_MODEL_LOCAL))
    print(f"saved fp16 {kind} model")


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "_one":
        export_one(sys.argv[2])
        return
    if sys.argv[1:] != ["export"]:
        sys.exit(__doc__)
    for kind in ("embed", "rerank"):      # separate processes keep peak memory to one model
        subprocess.run([sys.executable, __file__, "_one", kind], check=True)


if __name__ == "__main__":
    main()
