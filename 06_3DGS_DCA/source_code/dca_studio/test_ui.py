"""Run with python -B test_ui.py using a temporary port and fake builds."""

from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import re
import socket
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import expect, sync_playwright
import uvicorn

from engine import Job
from server import make_app


def fake_build(job):
    if job.state['quality'] == 'standard':
        masked = int(job.background != 'keep')
        if masked:
            Image.new('RGB', (1280, 360), 'green').save(job.root / 'masks.jpg')
        (job.root / 'viewer.html').write_text('<html>Test</html>', encoding='utf8')
        job.save(registered=2, masked=masked, mask_total=2, received_point=job.point)
        if job.background == 'gpu':
            job.save(segmentation='gpu288',mask_compute_ms=29,mask_average_ms=14.5,segmentation_seconds=1.3)
        job.finish('done', 'Đã dựng')
        return
    job.cancelled.wait()
    job.finish("cancelled", "Đã dừng")


@contextmanager
def isolated_server():
    # Reserve the exact address before starting Edge. Keep our own descriptor
    # open until the browser has closed, even if the server thread dies early.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reserved:
        if os.name == "nt":
            reserved.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"

        with TemporaryDirectory() as output, reserved.dup() as listener, \
                patch("server.PORT", port), patch("server.URL", origin), \
                patch.object(Job, "build", fake_build), \
                patch.object(Job, "run", side_effect=AssertionError("Unexpected GPU job")) as run:
            config = uvicorn.Config(make_app(Path(output)), log_level="warning", access_log=False)
            server = uvicorn.Server(config)
            worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            worker.start()
            try:
                deadline = time.monotonic() + 10
                while not server.started:
                    if not worker.is_alive() or time.monotonic() > deadline:
                        raise RuntimeError("Máy chủ kiểm thử không khởi động được.")
                    time.sleep(0.02)
                yield origin
            finally:
                server.should_exit = True
                worker.join(20)
                if worker.is_alive():
                    raise RuntimeError("Máy chủ kiểm thử chưa dừng.")
                run.assert_not_called()


def photo(index):
    stream = BytesIO()
    size = (480, 960) if index == 0 else (640, 360)
    Image.new("RGB", size, (index * 5, 70, 175)).save(stream, "PNG")
    return {"name": f"anh-{index:02}.png", "mimeType": "image/png", "buffer": stream.getvalue()}


class StudioUI(unittest.TestCase):
    def check_width(self, page):
        page.evaluate("document.fonts.ready")
        overflow = page.evaluate("""() => [...document.querySelectorAll(
            'html,body,main,header,dialog[open],main > section:not([hidden])'
        )].filter(el => el.scrollWidth > el.clientWidth + 1)
          .map(el => [el.id || el.tagName, el.scrollWidth, el.clientWidth])""")
        self.assertEqual(overflow, [], page.url)

    def exercise(self, page, width, files):
        page.goto(self.origin)
        expect(page.locator("#create")).to_be_visible()
        start = page.locator("#start")
        picker = page.locator("#photos")
        remove = page.locator("#grid button")
        expect(start).to_be_disabled()
        self.check_width(page)

        page.locator("[data-help]:visible").first.click()
        expect(page.locator("#help")).to_be_visible()
        expect(page.locator("#article li").first).to_be_visible()
        self.check_width(page)
        page.locator("#closeHelp").click()
        expect(page.locator("#help")).to_be_hidden()

        picker.set_input_files(files[:1])
        expect(remove).to_have_count(1)
        expect(start).to_be_disabled()
        picker.set_input_files(files[1:50])
        expect(remove).to_have_count(50)
        expect(start).to_be_enabled()
        self.check_width(page)
        picker.set_input_files(files[50:])
        expect(page.locator("#notice")).to_contain_text("50")
        expect(page.locator("#notice")).to_be_visible()
        expect(remove).to_have_count(50)
        page.locator("#clear").click()
        expect(remove).to_have_count(0)
        expect(start).to_be_disabled()

        picker.set_input_files(files[:3])
        expect(remove).to_have_count(3)
        remove.first.click()
        expect(remove).to_have_count(2)
        expect(start).to_be_enabled()
        name = f"Bộ ảnh thử nghiệm {width}"
        page.locator("#name").fill(name)
        page.locator('label:has(input[value="quick"])').click()
        expect(page.locator('input[value="quick"]')).to_be_checked()
        with page.expect_response(lambda r: r.url == self.origin + "/api/jobs"
                                  and r.request.method == "POST") as created:
            start.click()
        response = created.value
        self.assertEqual(response.status, 202, response.text())
        state = response.json()
        self.assertEqual(state["background"], "auto")
        self.assertEqual((state["name"], state["count"], state["quality"], state["status"]),
                         (name, 2, "quick", "running"))
        expect(page.locator("#working")).to_be_visible()
        expect(page.locator("#title")).to_have_text(name)
        expect(page.locator("#stop")).to_be_visible()
        self.check_width(page)
        page.reload()
        expect(page.locator("#title")).to_have_text(name)
        page.locator("#stop").click()
        expect(page.locator("#confirm")).to_be_visible()
        self.check_width(page)
        page.locator("#keep").click()
        expect(page.locator("#confirm")).to_be_hidden()
        page.locator("#stop").click()
        cancel_url = f"{self.origin}/api/jobs/{state['id']}/cancel"
        with page.expect_response(lambda r: r.url == cancel_url and r.request.method == "POST") as stopped:
            page.locator("#cancel").click()
        self.assertTrue(stopped.value.ok)
        expect(page.locator("#stop")).to_be_hidden()
        expect(page.locator("#working")).to_contain_text(re.compile("đã dừng", re.I))
        expect(page.locator("#retry")).to_be_visible()
        self.check_width(page)

        page.locator("#job .back").click()
        expect(page.locator("#projects")).to_be_visible()
        expect(page.locator("#list")).to_contain_text(name)
        page.reload()
        expect(page.locator("#projects")).to_be_visible()
        expect(page.locator("#list")).to_contain_text(name)
        self.check_width(page)

    def check_background(self, page, files):
        page.locator('#navNew').click()
        picker = page.locator('#photos')
        start = page.locator('#start')
        picture = page.locator('#firstPhoto')
        expect(page.locator('[value=auto]')).to_be_checked()
        page.locator('[value=point]').check()
        expect(picture).to_be_hidden()
        picker.set_input_files(files[:3])
        expect(start).to_be_disabled()
        expect(picture).to_be_visible()
        if page.viewport_size['width'] == 390:
            picture.tap()
        else:
            picture.click()
        expect(start).to_be_enabled()
        expect(page.locator('#pin')).to_be_visible()
        rect = picture.bounding_box()
        pin = page.locator('#pin').bounding_box()
        for axis, length in [('x', 'width'), ('y', 'height')]:
            self.assertAlmostEqual(pin[axis] + pin[length]/2, rect[axis] + rect[length]/2, delta=2)
        self.check_width(page)
        page.locator('#grid button').first.click()
        expect(start).to_be_disabled()
        expect(page.locator('#pin')).to_be_hidden()
        for mode in ('point', 'keep', 'fast', 'template', 'gpu', 'auto'):
            if mode != 'point':
                picker.set_input_files(files[:2])
                page.locator('[value=point]').check()
            expect(start).to_be_disabled()
            picture.scroll_into_view_if_needed()
            box = picture.bounding_box()
            picture.click(position={'x':box['width']*.25, 'y':box['height']*.75})
            expect(start).to_be_enabled()
            if mode != 'point':
                page.locator(f'[value={mode}]').check()
                expect(picture).to_be_hidden()
            self.check_width(page)
            with page.expect_response(lambda r: r.url == self.origin + "/api/jobs"
                                      and r.request.method == "POST") as created:
                start.click()
            self.assertEqual(created.value.status, 202, created.value.text())
            key = created.value.json()['id']
            expect(page.locator('#ready')).to_be_visible()
            job = page.request.get(f'{self.origin}/api/jobs/{key}').json()
            self.assertEqual(job['background'], mode)
            montage = page.locator('#masks img')
            if mode == 'point':
                for actual, expected in zip(job['received_point'], [.25, .75], strict=True):
                    self.assertAlmostEqual(actual, expected, delta=.015)
            else:
                self.assertIsNone(job['received_point'])
            if mode == 'gpu':
                expect(page.locator('#maskCount')).to_contain_text('AI GPU 288')
                expect(page.locator('#maskCount')).to_contain_text('14.5 ms/ảnh')
            if mode == 'keep':
                expect(montage).to_be_hidden()
                expect(page.locator('#maskCount')).to_contain_text('0/2')
            else:
                expect(page.locator('#maskCount')).to_contain_text('1/2')
                expect(montage).to_be_visible()
                expect(montage).to_have_attribute('src', f'/api/jobs/{key}/files/masks.jpg')
                page.wait_for_function("document.querySelector('#masks img').naturalWidth === 1280")
            self.check_width(page)
            page.locator('#other').click()
            expect(page.locator('[value=auto]')).to_be_checked()
            expect(page.locator('#pickPoint')).to_be_hidden()

    def test_studio(self):
        files = [photo(i) for i in range(51)]
        with isolated_server() as origin, sync_playwright() as pw:
            self.origin = origin
            browser = pw.chromium.launch(channel=None if os.environ.get('CI') else 'msedge', headless=True,
                                         args=["--disable-gpu", "--no-proxy-server"])
            try:
                for width, height in ((1440, 900), (390, 844)):
                    with self.subTest(width=width):
                        context = browser.new_context(viewport={"width": width, "height": height},
                                                      is_mobile=width == 390, has_touch=width == 390)
                        errors = []
                        page = context.new_page()
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                        try:
                            self.exercise(page, width, files)
                            self.check_background(page, files)
                        finally:
                            context.close()
                        self.assertFalse(errors, errors)
            finally:
                browser.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
