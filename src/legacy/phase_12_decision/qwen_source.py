"""Load the pinned Qwen3-14B reader backbone for the release."""
from functools import lru_cache
from pathlib import Path
import os

from common import ROOT, read
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = "40c069824f4251a91eefaf281ebe4c544efd3e18"
BASE = Path(os.environ.get("PHASE12_INSTRUCT", ROOT / "assets/phase_12_decision/qwen3_14b"))


@lru_cache(maxsize=1)
def source():
    spec = read(BASE / "source.json")
    assert spec["revision"] == REV and all((BASE / k).stat().st_size == v["size"] for k, v in spec["files"].items())
    tokenizer = AutoTokenizer.from_pretrained(BASE, use_fast=True, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    return tokenizer, model, device, ()
