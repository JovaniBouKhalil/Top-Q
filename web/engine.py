"""The models behind the website: loaded once, used by one worker thread.

Visitors' requests wait in a queue and run one at a time, because two generations at
once on a 2-core server would both be slower and could run out of memory. Texts and
results live only in memory and are deleted after JOB_TTL seconds.
"""
import os
import queue
import re
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # so "import qforge" works

from qforge import examples, study, text_utils  # noqa: E402

ADAPTER = "v2_8000_r4"      # the generator selected on validation (results/v2/generator_choice.json)
READER = "qa_lora_v2_retry_trainable.npz"      # the answer check selected on validation, with its
LIMITS = {"en": 0.36, "fr": 0.34, "ar": 0.32}  # confidence limits (results/v2/check_choice_retry.json)
TAU = 0.5                   # answerability threshold used in our evaluation
MAX_QUEUE = 10              # more waiting visitors than this get "busy, try again"
JOB_TTL = 30 * 60           # results are forgotten after 30 minutes


class Busy(Exception):
    """The waiting line is full."""


class Models:
    """T5Gemma 2 + LoRA, the XLM-R checker and the XLM-R answer reader."""

    def __init__(self):
        """Load the three models and run each one once, so JAX compiles them before the first visitor."""
        from qforge import answer_check, answerability, generator
        self._gen = generator
        self.model = generator.load_adapter(ADAPTER, rank=int(ADAPTER.split("_r")[1]),
                                            model=generator.text_only_model())
        generator.set_decoding(self.model, "greedy")
        clf = answerability.load()
        self.check = lambda qs, ws: answerability.predict_proba(clf, qs, ws)
        reader = answer_check.AnswerReader(answer_check.load(answer_check.QA_DIR / READER))
        self.read = lambda qs, ws, answers: reader.check(
            qs, ws, answers, [LIMITS[text_utils.detect_language(w)] for w in ws])
        # warm-up on an example chapter
        text = next(iter(examples.EXAMPLES.values()))
        spans = text_utils.split_sentences(text)
        warm = [text_utils.build_input(text, spans, i) for i in range(8)]
        self.write(warm[:4]); self.write(warm)
        self.check(["What is it?"], ["It is a test."])
        self.read(["What is it?"], ["It is a test."], ["a test"])

    def write(self, inputs):
        """One (question, answer) candidate per highlighted sentence."""
        return self._gen.generate_candidates(self.model, inputs, k=0)


def make_questions(models, text, n, on_stage=lambda name: None):
    """Full study-mode pipeline on one text. ``on_stage`` is told which step is running."""
    from qforge.answer_check import answers_agree
    t0 = time.time()

    def staged(name, fn):
        """fn, but announcing its step first."""
        def run(*args):
            on_stage(name)
            return fn(*args)
        return run

    on_stage("reading")
    clean = study.text_from_pages([text])
    kept, cands = study.study_questions(clean, n, staged("writing", models.write),
                                        staged("checking", models.check), tau=TAU,
                                        reader=staged("verifying", models.read))
    return {
        "language": text_utils.detect_language(clean or text),
        "sentences": len(text_utils.split_sentences(clean)),
        "seconds": round(time.time() - t0, 1),
        "questions": [{"question": c["question"], "answer": c["answer"], "source": c["sentence"],
                       "answerable": round(float(c["p_answerable"]), 3),
                       "verified": bool(c.get("reader_answer") and answers_agree(c["reader_answer"], c["answer"]))}
                      for c in kept],
        # every candidate that was not shown, with the reason (None = good, but a better one was chosen)
        "rejected": [{"question": c["question"], "answer": c["answer"],
                      "reason": c["reason"] or "a similar or better question was kept"}
                     for c in cands if c["reason"] != "kept"],
    }


class Engine:
    """Loads the models in the background, then runs the waiting jobs one by one."""

    def __init__(self, load=Models, run=make_questions):
        """``load`` and ``run`` are replaced by fakes in the tests."""
        self.state, self._load, self._run = "loading", load, run
        self._jobs, self._queue, self._lock = {}, queue.Queue(), threading.Lock()

    def start(self):
        """Start the worker thread; the website answers immediately while the models load."""
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, text, n):
        """Add a job to the line and return its id (a random one that cannot be guessed)."""
        now = time.time()
        with self._lock:
            # forget old results
            for k in [k for k, j in self._jobs.items() if j["done_at"] and now - j["done_at"] > JOB_TTL]:
                del self._jobs[k]
            if sum(j["status"] == "waiting" for j in self._jobs.values()) >= MAX_QUEUE:
                raise Busy
            job_id = uuid.uuid4().hex
            self._jobs[job_id] = dict(status="waiting", stage=None, result=None, created=now, done_at=None)
        self._queue.put((job_id, text, n))
        return job_id

    def job(self, job_id):
        """What the page shows for a job, or None if it does not exist (any more)."""
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            ahead = sum(o["status"] in ("waiting", "running") and o["created"] < j["created"]
                        for o in self._jobs.values()) if j["status"] == "waiting" else 0
            return {"status": j["status"], "stage": j["stage"], "ahead": ahead, "result": j["result"]}

    def _set(self, job_id, **values):
        with self._lock:
            self._jobs[job_id].update(values)

    def _work(self):
        """Worker thread: load the models, then take jobs from the line for ever."""
        try:
            models = self._load()
        except Exception:
            traceback.print_exc()
            self.state = "error"
            return
        self.state = "ready"
        while True:
            job_id, text, n = self._queue.get()
            self._set(job_id, status="running")
            try:
                result = self._run(models, text, n, lambda s: self._set(job_id, stage=s))
                self._set(job_id, status="done", result=result, done_at=time.time())
            except Exception as exc:
                # only the type of error is logged: the visitor's text must not end up in the logs
                print("job failed:", re.sub(r"\W+", " ", type(exc).__name__), flush=True)
                self._set(job_id, status="failed", done_at=time.time())
