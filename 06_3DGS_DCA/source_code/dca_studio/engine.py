"""One serial run of the local reconstruction tools in a private workspace."""
import json
import sys
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

from reconstruct import reconstruct

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class Stopped(Exception):
    pass


class Job:
    def __init__(self, directory: Path, name: str, quality: str, count: int):
        self.root = directory
        directory.mkdir(parents=True)
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.process = None
        self.background = 'keep'
        self.point = None
        self.state = dict(id=directory.name, name=name, quality=quality, count=count,
                          started=time.time(), registered=None, status='running',
                          message='Đang đọc bộ ảnh', percent=0)
        self.save()

    def save(self, **changes):
        with self.lock:
            self.state.update(changes)
            tmp = self.root / 'state.tmp'
            tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding='utf8')
            tmp.replace(self.root / 'state.json')

    def snapshot(self) -> dict:
        with self.lock:
            return self.state.copy()

    def check(self):
        if self.cancelled.is_set():
            raise Stopped()

    def log(self, msg):
        with (self.root / 'run.log').open('a', encoding='utf8') as f:
            print(msg, file=f)

    def report(self, percent, message):
        self.check()
        percent = max(self.state['percent'], min(percent, 99))
        self.save(percent=percent, message=message)
        line = f"[{percent}%] {message}"
        print(line, flush=True)
        self.log(line)

    def cancel(self):
        with self.lock:
            if self.state['status'] != 'running':
                return
            self.cancelled.set()
            if self.process and self.process.poll() is None:
                self.process.terminate()

    def run(self, args, cwd=None, on_line=None, env=None):
        self.log(subprocess.list2cmdline(list(map(str, args))))
        with self.lock:
            self.check()
            self.process = p = subprocess.Popen(
                args, cwd=cwd or self.root, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace',
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            with p.stdout, (self.root / 'run.log').open('a', encoding='utf8') as f:
                for line in p.stdout:
                    f.write(line)
                    f.flush()
                    if on_line:
                        on_line(line.rstrip())
            code = p.wait()
            self.check()
            if code:
                raise RuntimeError(f"{Path(args[0]).stem} dừng với mã {code}. Xem nhật ký để biết chi tiết.")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            with self.lock:
                self.process = None

    def build(self):
        try:
            def sfm_progress(percent, message):
                if self.background != 'keep':
                    percent = 10 + round((percent - 10) * .75)
                self.report(percent, message)
            if self.background == 'gpu':
                from subject_gpu import warmup
                warmup()
            registered = reconstruct(self.root, self.run, sfm_progress)
            self.save(registered=registered)
            self.check()
            if self.background != 'keep':
                from subject import isolate
                start = time.perf_counter()
                stats = isolate(self.root, self.point, self.report, fast=self.background == 'fast',
                                reuse=self.background == 'template', gpu=self.background == 'gpu')
                seconds = round(time.perf_counter() - start, 2)
                self.log(f"Tách nền ({stats['segmentation']}) mất {seconds} giây")
                if 'mask_compute_ms' in stats:
                    self.log(f"Thời gian mặt nạ: {json.dumps(stats)}")
                self.save(**stats, segmentation_seconds=seconds)
                self.check()
            from train import train
            train(self.root, self.state['quality'], self.run, self.report)
            self.report(94, 'Đang tạo trình xem 3D và tệp SPLAT')
            from export import export
            export(self.root)
            for file in ('model.ply', 'viewer.html', 'model.splat'):
                path = self.root / file
                if not path.is_file() or path.stat().st_size < 32:
                    raise RuntimeError('Không xuất được tệp mô hình. Hãy thử dựng lại.')
            self.report(99, 'Đang lưu mô hình')
            self.finish('done', 'Mô hình đã sẵn sàng')
        except Stopped:
            self.finish('cancelled', 'Đã dừng dựng mô hình.')
        except Exception as exc:
            self.log(traceback.format_exc())
            self.finish('failed', str(exc) if isinstance(exc, RuntimeError) else
                        'Không dựng được mô hình. Hãy kiểm tra nhật ký và dung lượng ổ đĩa.')

    def finish(self, status, message):
        # Discard only temporary files created inside this unique job directory.
        for part in ('sfm', 'input', 'scene', 'target'):
            shutil.rmtree(self.root / part, ignore_errors=True)
        with self.lock:
            if self.cancelled.is_set():
                status, message = 'cancelled', 'Đã dừng dựng mô hình.'
            pct = 100 if status == 'done' else self.state['percent']
            self.save(status=status, message=message, percent=pct, ended=time.time())
            self.log(f'[{pct}%] {message}')
            print(f'[{pct}%] {message}', flush=True)
