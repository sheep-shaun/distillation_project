import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

torch.set_num_threads(4)
hw2 = Path(__file__).resolve().parents[1] / "hw2" / "data"
data = Path(__file__).resolve().parent / "data"
data.mkdir(exist_ok=True)

# Переводим индекс в FP16 заранее, чтобы при поиске не держать обе копии
with np.load(hw2 / "index.npz") as index:
    np.savez(data / "index_fp16.npz", ids=index["ids"], vectors=index["vectors"].astype(np.float16))

# Экспортируем одну FP32-модель для обоих режимов ONNX Runtime
folder = data / "onnx"
folder.mkdir(exist_ok=True)
model = torch.load(hw2 / "fp32.pt", map_location="cpu", weights_only=False).eval()
tokenizer = AutoTokenizer.from_pretrained(hw2 / "tokenizer")
example = tokenizer("Какое озеро самое глубокое в мире?", return_tensors="pt")

# Длина вопроса меняется, размер батча всегда равен 1
torch.onnx.export(
    model,
    (example["input_ids"], example["attention_mask"]),
    str(folder / "model.onnx"),
    input_names=["input_ids", "attention_mask"],
    output_names=["hidden_state"],
    dynamic_axes={name: {1: "length"} for name in ["input_ids", "attention_mask", "hidden_state"]},
    opset_version=17,
)
del model

# Проверяем на одном вопросе, объединились ли сложение со смещением и GELU
inputs = {name: value.numpy() for name, value in example.items()}
levels = ort.GraphOptimizationLevel
for level in [levels.ORT_ENABLE_BASIC, levels.ORT_ENABLE_EXTENDED]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = level
    options.enable_profiling = True
    options.profile_file_prefix = str(data / level.name)
    session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
    session.run(None, inputs)
    events = json.loads(Path(session.end_profiling()).read_text())
    ops = [e["args"]["op_name"] for e in events if e["name"].endswith("kernel_time")]
    print(level.name, "BiasGelu:", ops.count("BiasGelu"))
    del session
