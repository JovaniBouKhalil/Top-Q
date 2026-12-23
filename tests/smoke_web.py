"""Website API without real models: limits, uploads, queue, errors.

    python tests/smoke_web.py
"""
import io
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))
import docx  # noqa: E402
import engine as E  # noqa: E402
import server  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

TEXT = "The Eiffel Tower was built in 1889 for the World Fair in Paris. It is 330 metres tall. " * 3
gate = threading.Event()


def fake_run(models, text, n, on_stage):
    """Waits for the test's signal, then answers (or fails on demand)."""
    on_stage("writing")
    gate.wait(10)
    if "FAIL" in text:
        raise ValueError(text)
    return {"questions": [], "n": n}


def wait(c, job, wanted):
    """Poll a job until it has the wanted status."""
    for _ in range(200):
        j = c.get(f"/api/jobs/{job}").json()
        if j["status"] == wanted:
            return j
        time.sleep(0.02)
    raise AssertionError((wanted, j))


with TestClient(server.create_app(E.Engine(load=lambda: None, run=fake_run))) as c:
    post = lambda **b: c.post("/api/jobs", json=b)
    # refused requests
    for body in [dict(text="short"), dict(text="x" * (server.MAX_CHARS + 1)), dict(text=TEXT, count=2), dict(text=TEXT, count=99),
                 dict(text=TEXT, count="6"), dict(text=5), dict()]:
        assert post(**body).status_code == 400, body
    assert c.post("/api/jobs", content=b"not json").status_code == 400
    assert c.post("/api/jobs", json=[1]).status_code == 400
    assert c.get("/api/jobs/unknown").status_code == 404
    # one running, then a full waiting line
    first = post(text=TEXT, count=5).json()["id"]
    assert wait(c, first, "running")["stage"] == "writing"
    ids = [post(text=TEXT + ("FAIL" if i == 0 else "")).json()["id"] for i in range(E.MAX_QUEUE)]
    assert c.get(f"/api/jobs/{ids[2]}").json()["ahead"] == 3
    assert post(text=TEXT).status_code == 503
    gate.set()
    assert wait(c, first, "done")["result"]["n"] == 5
    assert wait(c, ids[0], "failed")["result"] is None        # an error does not stop the next jobs
    wait(c, ids[-1], "done")
    # the longest allowed Arabic text, with every letter written as \\uXXXX (6 bytes), is accepted
    body = json.dumps(dict(text=("نص طويل " * server.MAX_CHARS)[:server.MAX_CHARS - 1] + "."))
    assert len(body) > 1024 * 1024 and c.post("/api/jobs", content=body).status_code == 202
    # uploads
    up = lambda name, data: c.post("/api/extract", params={"name": name}, content=data)
    assert "1889" in up("a.txt", TEXT.encode()).json()["text"]
    d, buf = docx.Document(), io.BytesIO()
    d.add_paragraph(TEXT); d.save(buf)
    assert "1889" in up("a.DOCX", buf.getvalue()).json()["text"]
    long = up("a.txt", (TEXT * (server.MAX_CHARS // len(TEXT) + 2)).encode()).json()
    assert long["shortened"] and len(long["text"]) == server.MAX_CHARS
    for name, data in [("a.exe", b"x" * 200), ("a.pdf", b"not a pdf"), ("a.docx", b"no"), ("a.txt", b""),
                       ("a.txt", b"x" * (server.MAX_FILE + 1))]:
        assert up(name, data).status_code == 400, name
    assert c.get("/../server.py").status_code == 404
print("smoke_web OK")
