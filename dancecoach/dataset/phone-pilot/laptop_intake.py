"""Start a local browser workspace for a pair of original phone recordings."""
# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi", "uvicorn", "python-multipart>=0.0.18"]
# ///
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
import threading
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
import uvicorn

from frame_review import prepare
from import_session import digest, ingest
from verify_action_review import verify


HERE = Path(__file__).resolve().parent
WORKSHEET_FILE = re.compile(r"(?:(?:index|annotate|mark-cues)\.html|(?:frame_review|action_review)\.(?:js|css)|frames-[12]/[0-9]{6,}\.jpg)")
WORKSPACE_VERSION = "DanceCoach paired intake v1\n"


@contextmanager
def workspace(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Lock the directory itself, including first-time initialization.
    import os
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This workspace is open in another laptop intake.") from exc
        marker = path / "workspace.txt"
        if not marker.exists():
            if any(path.iterdir()):
                raise ValueError("Choose a new folder or a previously created laptop intake folder.")
            marker.write_text(WORKSPACE_VERSION)
        elif marker.read_text() != WORKSPACE_VERSION:
            raise ValueError("Unrecognized workspace format.")
        yield path
    finally:
        os.close(fd)


def text_field(form, name):
    value = form.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Enter {name.replace('_', ' ')}.")
    return value.strip()


def create_intake(root, form):
    if (root / "intake").exists():
        raise HTTPException(409, "This workspace already has recordings. Reopen the cue worksheet.")
    kind = text_field(form, "kind")
    if kind not in ("synthetic-rehearsal", "real-pilot"):
        raise ValueError("Choose a recording origin.")
    subjects = [s.strip() for s in text_field(form, "dancer_aliases").split(",")]
    if any(not s or s == "__unidentified" for s in subjects) or len(set(subjects)) != len(subjects):
        raise ValueError("Enter distinct dancer aliases separated by commas.")
    tolerance = float(text_field(form, "max_skew_ms"))
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Enter a positive timing tolerance in milliseconds.")
    spec = dict(kind=kind, session_id=text_field(form,"session_id"), subjects=subjects,
                permission_reference=text_field(form,"permission_reference") if kind == "real-pilot" else None,
                cue_labels=["first cue", "middle cue", "last cue"], max_skew_ms=tolerance, cameras=[])
    with TemporaryDirectory(dir=root) as tmp:
        base = Path(tmp) / "intake"
        base.mkdir(mode=0o700)
        hashes = []
        for i in (1, 2):
            upload = form.get(f"camera{i}")
            if not isinstance(upload, UploadFile) or not upload.filename:
                raise ValueError(f"Choose the original recording from camera {i}.")
            suffix = Path(upload.filename).suffix.lower()
            if suffix not in (".mp4", ".mov", ".m4v", ".webm"):
                raise ValueError("Choose a phone video in MP4, MOV, M4V or WebM format.")
            dest = base / f"camera-{i}{suffix}"
            with dest.open("xb") as output:
                shutil.copyfileobj(upload.file, output, length=1024*1024)
            hashes.append(digest(dest))
            spec["cameras"].append(dict(id=f"phone-{i}", media=dest.name, view_note=text_field(form, f"view_{i}")))
        if hashes[0] == hashes[1]:
            raise ValueError("Both selections are the same recording. Choose the other camera’s original.")
        specification = base / "spec.json"
        specification.write_text(json.dumps(spec, indent=2) + "\n")
        prepare(specification, base / "worksheet", align_url="../align")
        base.rename(root / "intake")


def align(root, marks):
    spec = root / "intake/spec.json"
    if not spec.is_file():
        raise ValueError("Prepare the recordings before marking cues.")
    data = json.dumps(marks, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    identifier = sha256(data).hexdigest()
    parent = root / "alignments"
    parent.mkdir(mode=0o700, exist_ok=True)
    destination = parent / identifier
    if not destination.is_dir():
        with TemporaryDirectory(dir=parent) as tmp:
            base = Path(tmp) / "alignment"
            base.mkdir(mode=0o700)
            mark_file = Path(tmp) / "marks.json"
            mark_file.write_bytes(data)
            ingest(spec, base / "session", mark_file)
            prepare(base / "session/session.json", base / "review", session=True, align_url="../../align", save_review_url="review")
            base.rename(destination)
    return identifier


def keep_review(root, identifier, data):
    folder=root/"alignments"/identifier
    if not (folder/"session/session.json").is_file():
        raise HTTPException(404)
    records=folder/"verified-reviews"
    records.mkdir(mode=0o700,exist_ok=True)
    with TemporaryDirectory(dir=records) as tmp:
        draft=Path(tmp)/"review.json"
        draft.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n")
        result=verify(folder/"session/session.json",draft)
        destination=records/(result["sha256"]+".json")
        if not destination.exists():
            draft.rename(destination)
    return result


def application(root, origin, prefix):
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    lock = threading.Lock()

    @app.middleware("http")
    async def local_workspace(request, call_next):
        if request.headers.get("host") != origin.removeprefix("http://") or not request.url.path.startswith(prefix + "/"):
            return JSONResponse({"detail":"Unknown workspace."}, status_code=404)
        if request.method != "GET" and request.headers.get("origin") != origin:
            return JSONResponse({"detail":"Open the local intake page to continue."}, status_code=403)
        response = await call_next(request)
        response.headers.update({"Cache-Control":"no-store","Referrer-Policy":"no-referrer","X-Frame-Options":"DENY"})
        return response

    def commit(fn, *args):
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "The laptop is preparing a worksheet. Wait for it to finish.")
        try:
            return fn(root, *args)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except subprocess.CalledProcessError as exc:
            raise HTTPException(422, "Could not decode the original video and its frame timestamps.") from exc
        except OSError as exc:
            raise HTTPException(500, f"Local storage failed ({exc.strerror}).") from exc
        finally:
            lock.release()

    @app.get(prefix + "/")
    def home():
        template=(HERE / "laptop_intake.html").read_text()
        if (root/"intake/spec.json").is_file():
            spec=json.loads((root/"intake/spec.json").read_text())
            items=['<p><a href="worksheet/index.html">Mark the three shared cues</a></p>']
            alignments=sorted((root/"alignments").glob("[0-9a-f]"*64),key=lambda p:p.stat().st_mtime_ns)
            for n,folder in enumerate(alignments,1):
                session=json.loads((folder/"session/session.json").read_text())
                timing=session["timing"]
                url="aligned/"+folder.name
                count=sum(1 for _ in (folder/"verified-reviews").glob("*.json"))
                items.append(f'<p>Alignment {n} · {timing["paired_ticks"]} paired exposures · '
                             f'{abs(timing["independent_check_error_s"])*1000:.1f} ms middle cue discrepancy · '
                             f'<a href="{url}/index.html">Replay</a> · <a href="{url}/annotate.html">Annotate</a> · '
                             f'{count} saved review version(s)</p>')
            start=template.index('<form')
            end=template.index('</form>')+len('</form>')
            template=template[:start]+'<h2>'+escape(spec["session_id"])+'</h2>'+''.join(items)+template[end:]
        return HTMLResponse(template.replace("WORKSPACE_NAME", escape(root.name, quote=True)))

    @app.get(prefix + "/frame_review.css")
    def css():
        return FileResponse(HERE / "frame_review.css")

    @app.post(prefix + "/intake")
    async def upload(request: Request):
        async with request.form(max_files=2,max_fields=10) as form:
            await run_in_threadpool(commit, create_intake, form)
        return {"worksheet":"worksheet/index.html"}

    @app.post(prefix + "/align")
    async def submit_marks(request: Request):
        try:
            marks=await request.json()
        except ValueError as exc:
            raise HTTPException(422, "Invalid cue marks.") from exc
        if not isinstance(marks, dict):
            raise HTTPException(422, "Expected a set of cue marks.")
        identity=await run_in_threadpool(commit, align, marks)
        return {"replay":f"{prefix}/aligned/{identity}/index.html"}

    @app.post(prefix + "/aligned/{identifier}/review")
    async def save_review(identifier:str,request:Request):
        if not re.fullmatch("[0-9a-f]{64}",identifier):
            raise HTTPException(404)
        try:
            data=await request.json()
        except ValueError as exc:
            raise HTTPException(422,"Invalid review.") from exc
        if not isinstance(data,dict):
            raise HTTPException(422,"Expected a movement review.")
        return await run_in_threadpool(commit,keep_review,identifier,data)

    def asset(folder, name):
        if not WORKSHEET_FILE.fullmatch(name) or not (folder/name).is_file():
            raise HTTPException(404)
        return FileResponse(folder / name)

    @app.get(prefix + "/worksheet/{name:path}")
    def worksheet(name:str):
        return asset(root/"intake/worksheet", name)

    @app.get(prefix + "/aligned/{identifier}/{name:path}")
    def aligned(identifier:str, name:str):
        if not re.fullmatch("[0-9a-f]{64}",identifier):
            raise HTTPException(404)
        return asset(root/"alignments"/identifier/"review",name)

    return app


def run(root, open_browser):
    with workspace(root), socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        sock.listen()
        origin=f"http://127.0.0.1:{sock.getsockname()[1]}"
        prefix="/"+secrets.token_urlsafe(24)
        url=origin+prefix+"/"
        app=application(root, origin, prefix)
        server=uvicorn.Server(uvicorn.Config(app,access_log=False,log_level="warning"))
        print(url,flush=True)
        if open_browser:
            webbrowser.open(url)
        server.run(sockets=[sock])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    run(args.directory.resolve(), not args.no_browser)
