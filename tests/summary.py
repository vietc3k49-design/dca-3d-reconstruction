"""Gộp các tệp JUnit thành một bảng Markdown: python tests/summary.py THƯ_MỤC"""
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

NAMES = {
    "p01": "Bài 01 · Hình học Riemann", "p03": "Bài 03 · Tăng tốc DCA",
    "p04": "Bài 04 · Dựng hình đường phố", "p05": "Bài 05 · Bundle adjustment C++",
    "p06": "Bài 06 · Dừng sớm", "studio": "Bài 06 · DCA Studio",
    "p07": "Bài 07 · Hamiltonian", "p08": "Bài 08 · QP theo khối",
    "p09": "Bài 09 · Bề mặt giữ cạnh",
}


def main(folder):
    count = defaultdict(lambda: [0, 0, 0])  # đạt, hỏng, bỏ qua
    measured, failed = [], []
    for path in sorted(Path(folder).rglob("*.xml")):
        for case in ET.parse(path).iter("testcase"):
            match = re.search(r"test_(p\d\d)_", case.get("classname", ""))
            group = match[1] if match else "studio"
            bad = case.find("failure") is not None or case.find("error") is not None
            state = 1 if bad else 2 if case.find("skipped") is not None else 0
            count[group][state] += 1
            if bad:
                failed.append(f"- {path.stem}: `{case.get('name')}`")
            for item in case.iter("property"):
                measured.append((group, path.stem, item.get("name"), item.get("value")))
    print("## Kết quả kiểm thử\n\n| Phần | Đạt | Hỏng | Bỏ qua |\n|---|---:|---:|---:|")
    for key, name in NAMES.items():
        ok, bad, skipped = count[key]
        print(f"| {name} | {ok} | {bad} | {skipped} |" if ok + bad + skipped
              else f"| {name} | chưa chạy | | |")
    if failed:
        print("\n### Test hỏng\n\n" + "\n".join(failed))
    print("\n### Số đo được\n\n| Phần | Lượt chạy | Đại lượng | Giá trị |\n|---|---|---|---|")
    for group, job, name, value in sorted(measured):
        print(f"| {NAMES[group]} | {job} | {name} | {value.replace('|', '/')} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main(sys.argv[1])
