"""One-off: resolve the current commit of every Hugging Face repository into pins.json."""
import json
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi

from config import MODELS, TOKENIZERS

ids = sorted({t[1] for t in TOKENIZERS if t[0] == "hf"} | {m["tokenizer"] for m in MODELS.values()})
with ThreadPoolExecutor(4) as ex:
    pins = dict(zip(ids, ex.map(lambda i: HfApi().model_info(i).sha, ids)))
json.dump(pins, open("pins.json", "w"), indent=1)
