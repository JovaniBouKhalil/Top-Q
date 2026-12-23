"""QuestionForge website: serves the pages in web/static and a small JSON API.

    python web/server.py            then open http://127.0.0.1:7860

GET  /api/status        are the models ready?
GET  /api/examples      example chapters with their ready-made results
POST /api/extract       body = a PDF / DOCX / TXT file, ?name=chapter.pdf  ->  its text
POST /api/jobs          {"text": ..., "count": 6}  ->  {"id": ...}
GET  /api/jobs/{id}     progress, then the questions
"""
import contextlib
import io
import json
import os
import zipfile
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from engine import Busy, Engine

HERE = Path(__file__).resolve().parent
MAX_CHARS = 240_000             # about 80 pages of text
MIN_CHARS = 80
MAX_FILE = 20 * 1024 * 1024     # 20 MB (the page checks the same size: tool.js)
MAX_PAGES = 80
MAX_UNZIPPED = 60 * 1024 * 1024 # a .docx is a zip: refuse one that expands to a huge size


class BadInput(Exception):
    """A problem the visitor can fix; its message is shown on the page."""


async def read_body(request, limit):
    """The request body, refused as soon as it is larger than ``limit`` bytes."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise BadInput(f"This is too large. The limit is {limit // (1024 * 1024) or 1} MB.")
    return bytes(data)


def file_text(name, data):
    """Uploaded file -> clean sentences, one per line."""
    from qforge import study
    ext = Path(name).suffix.lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            pdf = PdfReader(io.BytesIO(data))
            if len(pdf.pages) > MAX_PAGES:
                raise BadInput(f"This PDF has {len(pdf.pages)} pages. Please upload {MAX_PAGES} pages or fewer.")
            pages = [p.extract_text() or "" for p in pdf.pages]
        elif ext == ".docx":
            import docx
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
                    raise BadInput("This Word file is too large.")
            pages = ["\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)]
        elif ext == ".txt":
            pages = [data.decode("utf-8", errors="ignore")]
        else:
            raise BadInput("Please upload a PDF, Word (.docx) or text file.")
    except BadInput:
        raise
    except Exception:
        raise BadInput("We could not read this file. It may be damaged or password-protected.")
    text = study.text_from_pages(pages)
    if len(text) < MIN_CHARS:
        raise BadInput("We found almost no text in this file. Scanned pages are images, so they cannot be read.")
    return text


async def status(request):
    """loading / ready / error."""
    return JSONResponse({"models": request.app.state.engine.state, "max_chars": MAX_CHARS})


async def example_list(request):
    """Ready-made results (made by web/make_examples.py), so visitors see output without waiting."""
    path = HERE / "examples.json"
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")) if path.exists() else [])


async def extract(request):
    """Text of an uploaded file. The file itself is never written to disk."""
    data = await read_body(request, MAX_FILE)
    text = await run_in_threadpool(file_text, request.query_params.get("name", ""), data)
    return JSONResponse({"text": text[:MAX_CHARS], "shortened": len(text) > MAX_CHARS})


async def create_job(request):
    """Check the request and put it in the line."""
    try:
        body = json.loads(await read_body(request, 2 * 1024 * 1024))
        text, count = body["text"], body.get("count", 6)
        assert isinstance(text, str) and type(count) is int
    except (ValueError, KeyError, TypeError, AttributeError, AssertionError):
        raise BadInput("The request is not valid.")
    text = text.strip()
    if len(text) < MIN_CHARS:
        raise BadInput("Please add a longer text: at least two or three sentences.")
    if len(text) > MAX_CHARS:
        raise BadInput(f"This text is too long. The limit is {MAX_CHARS:,} characters (about 80 pages).")
    if not 3 <= count <= 15:
        raise BadInput("Choose between 3 and 15 questions.")
    engine = request.app.state.engine
    if engine.state == "error":
        return JSONResponse({"error": "The models could not start. Please try again later."}, 503)
    try:
        return JSONResponse({"id": engine.submit(text, count)}, 202)
    except Busy:
        return JSONResponse({"error": "Many people are using the site. Please try again in a few minutes."}, 503)


async def get_job(request):
    """Progress or result of a job."""
    job = request.app.state.engine.job(request.path_params["id"])
    if job is None:
        return JSONResponse({"error": "This result has expired. Please generate it again."}, 404)
    return JSONResponse(job, headers={"Cache-Control": "no-store"})


async def bad_input(request, exc):
    """BadInput -> a 400 answer with a clear message."""
    return JSONResponse({"error": str(exc)}, 400)


def create_app(engine=None):
    """The web application (the tests give it an engine without real models)."""
    engine = engine or Engine()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        engine.start()
        yield

    app = Starlette(routes=[
        Route("/api/status", status), Route("/api/examples", example_list),
        Route("/api/extract", extract, methods=["POST"]), Route("/api/jobs", create_job, methods=["POST"]),
        Route("/api/jobs/{id}", get_job),
        Mount("/", StaticFiles(directory=HERE / "static", html=True)),
    ], exception_handlers={BadInput: bad_input}, lifespan=lifespan)
    app.state.engine = engine
    return app


if __name__ == "__main__":
    import uvicorn
    # 127.0.0.1 on a laptop; the Docker image sets HOST=0.0.0.0 so Hugging Face can reach it
    uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 7860)),
                access_log=False)
