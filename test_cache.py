import io
import json
import multiprocessing
import tempfile
import hashlib
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
import data

URL = "https://example.invalid/data"
BLOB = b"complete dataset"
SHA = hashlib.sha256(BLOB).hexdigest()

def _concurrent_download(cache, barrier, result):
    data.CACHE = cache
    replace = data.os.replace
    def synchronized_replace(src, dst):
        barrier.wait(10)
        replace(src, dst)
    try:
        with patch.object(data.os, "replace", side_effect=synchronized_replace), patch.object(data.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(BLOB)):
            result.put(("ok", data.get(URL, "file", SHA)))
    except Exception as exc:
        result.put(("error", type(exc).__name__))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        patcher = patch.object(data, "CACHE", self.dir.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_two_writers(self):
        barrier = Barrier(2)
        replace = data.os.replace
        def synchronized_replace(src, dst):
            barrier.wait(5)
            replace(src, dst)
        with patch.object(data.os, "replace", side_effect=synchronized_replace), patch.object(data.urllib.request,"urlopen",side_effect=lambda *a, **k: io.BytesIO(BLOB)):
            with ThreadPoolExecutor(max_workers=2) as pool:
                fs = [pool.submit(data.get, URL, "file", SHA) for _ in range(2)]
                self.assertEqual([f.result(timeout=10) for f in fs], [BLOB, BLOB])
        self.assertEqual((self.root/"file").read_bytes(),BLOB)
        self.assertEqual(list(self.root.glob("*.part")), [])

    def test_two_processes(self):
        # Independent interpreters, as in two parallel benchmark conditions.
        ctx = multiprocessing.get_context("spawn")
        barrier, results = ctx.Barrier(2), ctx.Queue()
        workers = [ctx.Process(target=_concurrent_download,
                               args=(self.dir.name, barrier, results)) for _ in range(2)]
        try:
            for worker in workers:
                worker.start()
            self.assertEqual([results.get(timeout=15) for _ in workers],
                             [("ok", BLOB), ("ok", BLOB)])
            for worker in workers:
                worker.join(5)
                self.assertEqual(worker.exitcode, 0)
            self.assertEqual((self.root / "file").read_bytes(), BLOB)
            self.assertEqual(list(self.root.glob("*.part")), [])
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                if worker.pid is not None:
                    worker.join(5)
            results.close()
            results.join_thread()

    def test_invalid_checksum_not_published(self):
        with patch.object(data.urllib.request,"urlopen",return_value=io.BytesIO(b"bad")):
            with self.assertRaises(ValueError):
                data.get(URL,"file",SHA)
        self.assertFalse((self.root/"file").exists())

    def test_replacement_error_cleanup(self):
        with patch.object(data.urllib.request,"urlopen",return_value=io.BytesIO(BLOB)), patch.object(data.os,"replace",side_effect=OSError("simulated")):
            with self.assertRaises(OSError):
                data.get(URL,"file",SHA)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_valid_cached_file_no_network(self):
        (self.root/"file").write_bytes(BLOB)
        with patch.object(data.urllib.request,"urlopen",side_effect=AssertionError("network forbidden")):
            self.assertEqual(data.get(URL,"file",SHA),BLOB)

    def test_invalid_existing_cache_rejected(self):
        (self.root/"file").write_bytes(b"bad")
        with patch.object(data.urllib.request,"urlopen",side_effect=AssertionError("network forbidden")):
            with self.assertRaises(ValueError):
                data.get(URL,"file",SHA)

    def test_empty_jsonl_not_published(self):
        with patch.object(data.urllib.request,"urlopen",return_value=io.BytesIO(b"")):
            with self.assertRaises(ValueError):
                data.belebele(["eng_Latn"])
        self.assertFalse((self.root/"belebele/eng_Latn.jsonl").exists())

    def test_valid_paired_seeded_questions(self):
        blob = b"\n".join(json.dumps(dict(link=str(i),question_number=1,text="a\u2028b"),ensure_ascii=False).encode() for i in range(900))
        with patch.object(data.urllib.request,"urlopen",side_effect=lambda *a, **k: io.BytesIO(blob)):
            rows = data.belebele(["eng_Latn","kor_Hang"], n=10)
        self.assertEqual(rows["eng_Latn"],rows["kor_Hang"])
        self.assertEqual(len(rows["eng_Latn"]),10)
        with patch.object(data.urllib.request,"urlopen",side_effect=AssertionError("network forbidden")):
            self.assertEqual(rows,data.belebele(["eng_Latn","kor_Hang"],n=10))

    def test_duplicate_question_not_published(self):
        row=b'{"link":"a","question_number":1}'
        with patch.object(data.urllib.request,"urlopen",return_value=io.BytesIO(b"\n".join([row]*900))):
            with self.assertRaisesRegex(ValueError,"duplicate"):
                data.belebele(["eng_Latn"])
        self.assertFalse((self.root/"belebele/eng_Latn.jsonl").exists())

if __name__ == "__main__":
    unittest.main()
