"""Chạy self-test CUDA của Bài 08 trên máy có GPU và lưu bằng chứng vào gpu_evidence.json.

    python tests/gpu_check.py

CI đối chiếu mã băm trong bằng chứng với mã nguồn hiện tại.
"""
import datetime
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = "08_DCA_Block_Quadratic_Gaussian_Splatting/source_code/runs/lego_gpu_qp2_paper2"
evidence_path = Path(__file__).with_name("gpu_evidence.json")


def source_hashes():
    # Bỏ khác biệt CRLF/LF giữa Windows và Linux.
    return {name: hashlib.sha256((ROOT / DIR / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("nvrtc_gpu_qp2.py", "gpu_qp2_kernels.cu")}


def main():
    import torch
    spec = importlib.util.spec_from_file_location("qp2", ROOT / DIR / "nvrtc_gpu_qp2.py")
    qp2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qp2)
    with tempfile.TemporaryDirectory() as folder:
        qp2.CU_DIR = Path(folder)  # self-test ghi JSON vào CU_DIR, giữ nguyên bản đã lưu
        result = qp2.run_self_test()
    evidence = {"date": datetime.date.today().isoformat(), "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__, "sources": source_hashes(), "result": result}
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
    print("Saved", evidence_path)


if __name__ == "__main__":
    main()
