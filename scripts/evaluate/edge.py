"""Export the grader to ONNX, make a smaller 8-bit copy, and compare size, speed and answers.

--install also enables nothing by itself: set grading.use_onnx to true in configs/config.yaml to use it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import cohen_kappa_score

from src.core.fundus_preprocess import to_model_input
from src.core.grading_ops import calibrate, pick_grade
from src.models.packages import load_package


def main():
    model, meta = load_package("dr_grader", torch.device("cpu"))
    size = meta["input_size"]
    df = pd.read_csv(ROOT / "data/processed/aptos_splits.csv")
    pick = lambda split, n: df[df.split == split].sample(n, random_state=3)
    load = lambda ids: [to_model_input(cv2.resize(cv2.imread(str(ROOT / f"data/processed/aptos_640/{i}.jpg")), (size, size),
                                                  interpolation=cv2.INTER_AREA))[None] for i in ids]
    full, small = ROOT / "models/dr_grader.onnx", ROOT / "models/dr_grader_int8.onnx"
    torch.onnx.export(model, torch.from_numpy(load(pick("val", 1).id_code)[0]), str(full), input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}}, opset_version=17)
    prepared = ROOT / "outputs/evaluation/_prepared.onnx"
    quant_pre_process(str(full), str(prepared))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.data = iter([{"image": x} for x in load(pick("train", 48).id_code)])

        def get_next(self):
            return next(self.data, None)

    quantize_static(str(prepared), str(small), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    prepared.unlink()

    test = pick("test", 150)
    xs = load(test.id_code)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    torch.set_num_threads(4)
    sessions = {k: ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for k, p in (("onnx", full), ("onnx_int8", small))}

    def torch_run(x):
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()[0]

    runners = {"pytorch": torch_run, **{k: (lambda x, s=s: s.run(None, {"image": x})[0][0]) for k, s in sessions.items()}}
    sizes = {"pytorch": ROOT / "models/dr_grader.pth", "onnx": full, "onnx_int8": small}
    out, base = {"photos": len(test), "cpu_threads": 4, "versions": {}}, None
    for name, run in runners.items():
        run(xs[0])
        t = time.perf_counter()
        z = np.stack([run(x) for x in xs])
        ms = 1000 * (time.perf_counter() - t) / len(xs)
        c = np.stack([calibrate(v, meta) for v in z])
        grade = np.array([pick_grade(v, meta) for v in c])
        base = (grade, c) if base is None else base
        out["versions"][name] = {"file_mb": round(sizes[name].stat().st_size / 1e6, 1), "ms_per_photo": round(ms, 1),
                                 "same_grade_as_pytorch": float((grade == base[0]).mean()),
                                 "largest_change_in_referable_chance": float(np.abs(c[:, 1] - base[1][:, 1]).max()),
                                 "kappa": float(cohen_kappa_score(test.diagnosis, grade, weights="quadratic"))}
    (ROOT / "outputs/evaluation/edge.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
