"""Loopback-only DCA Studio. One worker owns the GPU, regardless of browser tabs."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import shutil
import socket
import threading
import time
from uuid import uuid4
import webbrowser

import uvicorn
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from engine import Job, Stopped
from photos import MAX_FILE_BYTES, MAX_PHOTOS, prepare

BASE = Path(__file__).resolve().parent
WEB = BASE / 'web'
HOST = '127.0.0.1'
PORT = int(os.environ.get('DCA_STUDIO_PORT', '8765'))
URL = f'http://{HOST}:{PORT}'
OUTPUT = BASE.parent / 'stage1_ryzen5_output' / 'DCA_Studio'
ARTIFACTS = {'model.ply', 'model.splat', 'viewer.html'}
PUBLIC = ARTIFACTS | {'cover.jpg', 'masks.jpg', 'run.log'}


def error(message, code=400):
    return JSONResponse({'error': message}, status_code=code)


def make_app(output: Path):
    output = Path(output).resolve()
    output.mkdir(exist_ok=True, parents=True)
    jobs = {}
    active = None
    thread = None
    accepting = asyncio.Lock()
    for path in output.glob('*/state.json'):
        key = path.parent.name
        if not re.fullmatch('[a-f0-9]{32}', key):
            continue
        try:
            state = json.loads(path.read_text(encoding='utf8'))
            if state['id'] != key or not isinstance(state['started'], (int, float)):
                continue
            if state['status'] == 'running':
                state.update(status='failed', message='Lần chạy trước bị gián đoạn. Hãy chọn lại ảnh để dựng lại.',
                             ended=path.stat().st_mtime)
            jobs[key] = state
        except (ValueError, OSError, TypeError, KeyError):
            continue

    @asynccontextmanager
    async def lifespan(app):
        yield
        if active:
            active.cancel()
        if thread and thread.is_alive():
            await asyncio.to_thread(thread.join, 15)

    def snapshot(key):
        if active and active.root.name == key:
            return active.snapshot()
        state = jobs.get(key)
        return state.copy() if state else None

    async def index(request):
        return FileResponse(WEB / 'index.html', headers={'X-DCA-Background': '1'})

    async def history(request):
        rows = [snapshot(key) for key in jobs]
        return JSONResponse(sorted(rows, key=lambda row: row['started'], reverse=True))

    async def create(request):
        nonlocal active, thread
        if accepting.locked() or (active and active.snapshot()['status'] == 'running'):
            return error('Đang dựng một dự án khác. Hãy chờ hoặc dừng lượt đó trước.', 409)
        size = request.headers.get('content-length', '')
        if not size.isdigit() or int(size) > MAX_PHOTOS * (MAX_FILE_BYTES + 4096) + 65536:
            return error('Mỗi lần chọn tối đa 50 ảnh, mỗi ảnh tối đa 25 MB.', 413)
        if not request.headers.get('content-type', '').startswith('multipart/form-data'):
            return error('Hãy chọn các tệp ảnh.')
        if shutil.disk_usage(output).free < 2 * 1024**3 + 2 * int(size):
            return error('Ổ đĩa còn ít dung lượng. Hãy giải phóng thêm dung lượng trước khi dựng.', 507)
        async with accepting:
            try:
                async with request.form(max_files=MAX_PHOTOS, max_fields=4, max_part_size=4096) as form:
                    files = form.getlist('photos')
                    if (not 2 <= len(files) <= MAX_PHOTOS or
                            any(not isinstance(f, UploadFile) for f in files) or
                            set(form) - {'name', 'quality', 'photos', 'background', 'point'}):
                        return error('Chọn từ 2 đến 50 ảnh cho mỗi lượt dựng.')
                    quality = form.get('quality', 'standard')
                    if quality not in ('quick', 'standard'):
                        return error('Chế độ dựng không hợp lệ.')
                    background = form.get('background', 'keep')
                    if background not in ('auto', 'keep', 'point', 'fast', 'template', 'gpu') or len(form.getlist('background')) > 1:
                        return error('Chế độ xử lý nền không hợp lệ.')
                    point = None
                    if background == 'point':
                        raw = form.get('point')
                        if not isinstance(raw, str) or len(form.getlist('point')) != 1:
                            return error('Hãy chọn một điểm trên vật thể.')
                        try:
                            point = json.loads(raw)
                        except (ValueError, RecursionError):
                            return error('Tọa độ điểm không hợp lệ.')
                        if (not isinstance(point, list) or len(point) != 2 or
                                not all(type(v) in (int, float) and 0 <= v <= 1 for v in point)):
                            return error('Tọa độ điểm phải gồm hai số từ 0 đến 1.')
                    elif 'point' in form:
                        return error('Chỉ gửi tọa độ khi chọn vật thể bằng điểm.')
                    name = form.get('name', '')
                    if not isinstance(name, str) or len(name) > 80:
                        return error('Tên dự án dài tối đa 80 ký tự.')
                    name = ' '.join(name.split()) or time.strftime('Mô hình %d-%m %Hh%M')
                    key = uuid4().hex
                    active = job = Job(output / key, name, quality, len(files))
                    jobs[key] = job.state
                    try:
                        job.background = background
                        job.point = point
                        job.save(background=background)
                        await asyncio.to_thread(prepare, [(f.filename, f.file) for f in files], job.root, job.report)
                        job.check()
                        thread = threading.Thread(target=job.build, name='reconstruction', daemon=True)
                        thread.start()
                    except Stopped:
                        job.finish('cancelled', 'Đã dừng dựng mô hình.')
                    except Exception as exc:
                        jobs.pop(key, None)
                        active = None
                        shutil.rmtree(job.root, ignore_errors=True)
                        if isinstance(exc, ValueError):
                            return error(str(exc), 422)
                        raise
                    return JSONResponse(job.snapshot(), status_code=202)
            except HTTPException:
                return error('Không đọc được bộ ảnh. Chọn tối đa 50 ảnh mỗi lượt.')
            except OSError:
                return error('Không thể lưu ảnh. Hãy kiểm tra dung lượng ổ đĩa.', 507)

    async def details(request):
        state = snapshot(request.path_params['key'])
        return JSONResponse(state) if state else error('Không tìm thấy dự án.', 404)

    async def cancel(request):
        key = request.path_params['key']
        if key not in jobs:
            return error('Không tìm thấy dự án.', 404)
        if active and active.root.name == key:
            active.cancel()
        return JSONResponse(snapshot(key))

    async def file(request):
        key = request.path_params['key']
        name = request.path_params['file']
        state = snapshot(key)
        if not state or name not in PUBLIC:
            return error('Không tìm thấy tệp.', 404)
        if name in ARTIFACTS and state['status'] != 'done':
            return error('Chưa có kết quả.', 404)
        path = output / key / name
        if not path.is_file() or path.resolve().parent != output / key:
            return error('Không tìm thấy tệp.', 404)
        download = name not in ('viewer.html', 'cover.jpg', 'masks.jpg', 'run.log') or 'download' in request.query_params
        return FileResponse(path, filename=name if download else None,
                            media_type='text/plain; charset=utf-8' if name == 'run.log' else None)

    app = Starlette(lifespan=lifespan, routes=[
        Route('/', index),
        Route('/api/jobs', history, methods=['GET']),
        Route('/api/jobs', create, methods=['POST']),
        Route('/api/jobs/{key}', details),
        Route('/api/jobs/{key}/cancel', cancel, methods=['POST']),
        Route('/api/jobs/{key}/files/{file}', file),
        Mount('/web', StaticFiles(directory=WEB))
    ])

    async def local_only(request, call_next):
        if request.headers.get('host') != f'{HOST}:{PORT}':
            return error('Chỉ dùng trên máy này.', 403)
        if (request.headers.get('origin', URL) != URL or
                request.headers.get('sec-fetch-site') == 'cross-site' or
                (request.method != 'GET' and request.headers.get('x-dca-studio') != '1')):
            return error('Yêu cầu không hợp lệ. Vui lòng mở lại DCA Studio.', 403)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'SAMEORIGIN'
        response.headers['Referrer-Policy'] = 'no-referrer'
        return response
    app.add_middleware(BaseHTTPMiddleware, dispatch=local_only)
    return app


if __name__ == '__main__':
    # An earlier Studio may still be serving the old upload API. Leave its
    # running jobs alone and use the adjacent loopback port during upgrades.
    if PORT == 8765:
        import urllib.request
        try:
            with urllib.request.urlopen(URL, timeout=1) as response:
                if not response.headers.get('X-DCA-Background') and b'DCA Studio' in response.read(2048):
                    PORT = 8766
                    URL = f'http://{HOST}:{PORT}'
        except OSError:
            pass
    # Bind before reading project history so a second click reuses the original process.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name == 'nt':
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((HOST, PORT))
        except OSError:
            import urllib.request
            try:
                with urllib.request.urlopen(URL, timeout=2) as response:
                    if b'DCA Studio' not in response.read(2048):
                        raise ValueError()
            except Exception:
                raise SystemExit(f'Cổng {PORT} đang bận. Hãy đóng ứng dụng đang dùng cổng này.')
            webbrowser.open(URL)
        else:
            server = uvicorn.Server(uvicorn.Config(make_app(OUTPUT), log_level='warning', access_log=False))
            print(f'DCA Studio   {URL}\nLưu kết quả tại {OUTPUT}\nGiữ cửa sổ này khi dựng. Nhấn Ctrl+C để thoát.', flush=True)
            if '--no-browser' not in __import__('sys').argv:
                threading.Timer(1, webbrowser.open, args=(URL,)).start()
            server.run(sockets=[sock])
