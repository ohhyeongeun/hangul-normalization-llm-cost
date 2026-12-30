"""A local llama.cpp server that is fed token ids, so the model's own Hugging Face tokenizer decides what it reads."""
import hashlib
import json
import os
import platform
import socket
import subprocess
import time
import urllib.error
import urllib.request
import zipfile

from config import LLAMA, MODELS
from data import CACHE

PINS = json.load(open("pins.json"))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def server_binary():
    """LLAMA_SERVER if set, else the pinned official Windows build."""
    if os.environ.get("LLAMA_SERVER"):
        return os.environ["LLAMA_SERVER"]
    if platform.system() != "Windows":
        raise RuntimeError(f"set LLAMA_SERVER to a llama-server binary (this study used {LLAMA['tag']})")
    folder = os.path.join(CACHE, "llama-vulkan-" + LLAMA["tag"])
    exe = os.path.join(folder, "llama-server.exe")
    if not os.path.exists(exe):
        os.makedirs(folder, exist_ok=True)
        archive = os.path.join(CACHE, "llama.zip")
        urllib.request.urlretrieve(LLAMA["url"], archive)
        if _sha(archive) != LLAMA["sha256"]:
            raise ValueError("llama.cpp archive checksum mismatch")
        zipfile.ZipFile(archive).extractall(folder)
        os.remove(archive)
    return exe


class Model:
    def __init__(self, label, ctx=8192):
        self.restarts = 0
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        m = MODELS[label]
        self.tok = Tokenizer.from_file(hf_hub_download(m["tokenizer"], "tokenizer.json", revision=PINS[m["tokenizer"]]))
        self.tok.no_truncation()
        self.tok.no_padding()
        weights = hf_hub_download(m["gguf"], m["file"], revision=m["sha"])
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        threads = os.environ.get("KTC_THREADS", "4")
        os.makedirs("out", exist_ok=True)
        self.log = open("out/server.log", "w")
        self.args = [server_binary(), "-m", weights, "--host", "127.0.0.1", "--port", str(self.port), "-c", str(ctx), "-np", "1",
                     "-t", threads, "-tb", threads, "--no-webui", "--cache-ram", "0"]
        self.start()

    def start(self):
        self.proc = subprocess.Popen(self.args, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see out/server.log")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2).status == 200:
                    return
            except OSError:
                time.sleep(.2)
        self.close()
        raise RuntimeError("llama-server did not become ready")

    def encode(self, text, special=True):
        return self.tok.encode(text, add_special_tokens=special).ids

    def complete(self, ids, **opts):
        body = {"prompt": ids, "cache_prompt": False, "temperature": 0, "n_predict": 1, **opts}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=600))
        except (ConnectionError, urllib.error.URLError) as e:
            if isinstance(e, urllib.error.HTTPError) or self.restarts >= 3:
                raise
            self.restarts += 1  # the server died: start it again and repeat this prompt
            self.proc.kill()
            self.proc.wait(30)
            self.start()
            return self.complete(ids, **opts)

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:  # slow to leave the GPU: never lose finished answers over it
            self.proc.kill()
            try:
                self.proc.wait(120)
            except subprocess.TimeoutExpired:
                print("llama-server is still closing", flush=True)
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
