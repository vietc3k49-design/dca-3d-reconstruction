"""Exercise the local HTTP API without starting COLMAP or Brush."""

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from starlette.testclient import TestClient

from engine import Job
from server import make_app


HEADERS = {"X-DCA-Studio": "1"}
JOBS = "/api/jobs"


def photo(index):
    stream = io.BytesIO()
    Image.new("RGB", (160, 160), (index, 20, 80)).save(stream, "PNG")
    return "photos", (f"{index}.png", stream.getvalue(), "image/png")


class ServerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.started = threading.Event()
        self.finished = threading.Event()

        def hold(job):
            self.started.set()
            try:
                job.cancelled.wait(5)
                job.finish("cancelled", "Đã dừng")
            finally:
                self.finished.set()

        self.build = self.enterContext(patch.object(Job, "build", autospec=True, side_effect=hold))
        self.enterContext(patch.object(Job, "run", side_effect=AssertionError("Unexpected GPU job")))
        self.client = self.enterContext(TestClient(make_app(root), base_url="http://127.0.0.1:8765"))
        self.addCleanup(self.release_worker)

    def release_worker(self):
        if self.build.called:
            self.build.call_args.args[0].cancelled.set()
            self.assertTrue(self.finished.wait(3))

    def submit(self, indices=(1, 2), quality="quick", headers=HEADERS, name=None, **fields):
        fields["quality"] = quality
        if name is not None:
            fields["name"] = name
        return self.client.post(JOBS, headers=headers, data=fields, files=[photo(i) for i in indices])

    def start(self, **kwargs):
        response = self.submit(**kwargs)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.started.wait(3))
        job = response.json()
        self.assertEqual(job["status"], "running")
        self.assertEqual(job["count"], 2)
        self.assertEqual(job["quality"], kwargs.get("quality", "quick"))
        self.assertEqual(job["background"], kwargs.get("background", "keep"))
        return f"{JOBS}/{job['id']}"

    def test_point_reaches_worker_and_mode_is_saved(self):
        self.start(name="Điểm chọn", background="point", point="[0.25, 1]")
        job = self.build.call_args.args[0]
        self.assertEqual(job.background, "point")
        self.assertEqual(job.point, [0.25, 1])
        state = json.loads((job.root / "state.json").read_text(encoding="utf8"))
        self.assertEqual(state["background"], "point")
        self.assertNotIn("point", state)

    def test_auto_and_mask_preview(self):
        url = self.start(background="auto") + "/files/masks.jpg"
        job = self.build.call_args.args[0]
        self.assertEqual(job.background, "auto")
        self.assertIsNone(job.point)
        self.assertEqual(self.client.get(url).status_code, 404)
        preview = job.root / "masks.jpg"
        Image.new("RGB", (16, 16)).save(preview)
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, preview.read_bytes())
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertNotIn("content-disposition", response.headers)
        self.assertIn("attachment", self.client.get(url + "?download").headers["content-disposition"])

    def test_invalid_background_rejected_before_job_creation(self):
        cases = [dict(background="unknown"), dict(background="point"),
                 dict(background="auto", point="[0,1]"), dict(background="keep", point="[0,1]")]
        cases.extend(dict(background="point", point=value) for value in (
            "bad", "null", "{}", "[0]", "[0,1,2]", "[true,1]", '["0",1]',
            "[-0.1,0]", "[0,1.1]", "[NaN,0]", "[0,Infinity]"))
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(self.submit(**case).status_code, 400)
        self.build.assert_not_called()
        self.assertEqual(self.client.get(JOBS).json(), [])

    def test_invalid_uploads_never_start_worker(self):
        for options in ({"indices": (1,)}, {"indices": range(51)}, {"indices": (1, 1)},
                        {"quality": "unknown"}, {"headers": {}},
                        {"headers": {**HEADERS, "Origin": "https://example.invalid"}}):
            with self.subTest(options=options):
                response = self.submit(**options)
                self.assertIn(response.status_code, range(400, 500), response.text)
                self.build.assert_not_called()
                self.assertEqual(self.client.get(JOBS).json(), [])

    def test_running_job_blocks_second_submission_and_can_be_cancelled(self):
        url = self.start(name="Mẫu thử")
        running = self.client.get(url).json()
        self.assertEqual(running["name"], "Mẫu thử")
        self.assertEqual(running["status"], "running")
        self.assertEqual(self.client.get(JOBS).json(), [running])
        self.assertEqual(self.submit().status_code, 409)
        self.build.assert_called_once()
        self.assertIn(self.client.post(url + "/cancel").status_code, range(400, 500))
        self.assertFalse(self.build.call_args.args[0].cancelled.is_set())
        response = self.client.post(url + "/cancel", headers=HEADERS)
        self.assertIn(response.status_code, (200, 202, 204), response.text)
        self.assertTrue(self.build.call_args.args[0].cancelled.is_set())
        self.assertTrue(self.finished.wait(3))
        self.assertEqual(self.client.get(url).json()["status"], "cancelled")

        self.started.clear()
        self.finished.clear()
        next_url = self.start()
        history = self.client.get(JOBS).json()
        self.assertEqual([f"{JOBS}/{row['id']}" for row in history], [next_url, url])

    def test_only_public_job_files_are_served(self):
        url = self.start(quality="standard") + "/files/"
        cover = self.client.get(url + "cover.jpg")
        self.assertEqual(cover.status_code, 200)
        self.assertTrue(cover.content.startswith(b"\xff\xd8"))
        for path in ("state.json", "input%2F0001.jpg", "..%2Fstate.json", "..%5Cstate.json"):
            with self.subTest(path=path):
                self.assertIn(self.client.get(url + path).status_code, range(400, 500))


if __name__ == "__main__":
    unittest.main()
