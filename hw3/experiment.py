import argparse
import csv
import os
import resource
from collections import defaultdict
from pathlib import Path
from time import perf_counter

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["fp32", "int8", "onnx_basic", "onnx_extended"])
parser.add_argument("--mmap", action="store_true")
parser.add_argument("--threads", type=int, choices=[1, 2, 4], default=4)
parser.add_argument("--test", choices=["control", "padding", "sort", "fp16"])
args = parser.parse_args()

# Задаем число потоков до загрузки библиотек
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VECLIB_MAXIMUM_THREADS"] = str(args.threads)
os.environ["OMP_NUM_THREADS"] = str(args.threads)

import numpy as np
import psutil
import pyarrow.parquet as pq
import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer

torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
torch.backends.quantized.engine = "qnnpack"

hw2 = Path(__file__).resolve().parents[1] / "hw2" / "data"
data = Path(__file__).resolve().parent / "data"
tokenizer = AutoTokenizer.from_pretrained(hw2 / "tokenizer")
padding = "max_length" if args.test == "padding" else False

use_onnx = args.model.startswith("onnx")
if use_onnx:
    import onnxruntime as ort

    # Для обоих запусков берем один граф и меняем только уровень оптимизации
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    if args.model == "onnx_basic":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    else:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    folder = data / "onnx"
    model = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
    size = sum(p.stat().st_size for p in folder.iterdir())
else:
    # С mmap страницы весов читаются по мере обращения
    path = hw2 / f"{args.model}.pt"
    model = torch.load(path, map_location="cpu", weights_only=False, mmap=args.mmap).eval()
    size = path.stat().st_size

index_path = data / "index_fp16.npz" if args.test == "fp16" else hw2 / "index.npz"
with np.load(index_path) as index:
    ids = index["ids"].tolist()
    vectors = torch.from_numpy(index["vectors"])

queries = pq.read_table(hw2 / "queries.parquet", use_threads=False).to_pydict()
answers = defaultdict(set)
for row in pq.read_table(hw2 / "qrels.parquet", use_threads=False).to_pylist():
    if row["score"] > 0:
        answers[row["query-id"]].add(row["corpus-id"])


@torch.inference_mode()
def search(question):
    inputs = tokenizer([question], max_length=64, truncation=True, padding=padding,
                       return_tensors="np" if use_onnx else "pt")
    if use_onnx:
        hidden = torch.from_numpy(model.run(None, dict(inputs))[0])
    else:
        hidden = model(**inputs).last_hidden_state

    # Вопрос и абзацы представлены нормированными векторами первого токена
    vector = normalize(hidden[:, 0], dim=1)[0]
    start = perf_counter()
    # Для индекса FP16 приводим к тому же типу только вектор вопроса
    scores = vectors @ vector.to(vectors.dtype)
    if args.test == "sort":
        top = scores.argsort(descending=True)[:5].tolist()
    else:
        top = scores.topk(5).indices.tolist()
    docs = [ids[i] for i in top]
    return docs, (perf_counter() - start) * 1000


# Прогрев не входит в замеры, затем проходим все вопросы с начала
for question in queries["text"][:20]:
    search(question)

process = psutil.Process()
rows = []
for q, question in zip(queries["_id"], queries["text"]):
    start = perf_counter()
    docs, index_ms = search(question)
    ms = (perf_counter() - start) * 1000

    # Проверку ответа и замер памяти выполняем за пределами таймера
    hit = int(bool(answers[q].intersection(docs)))
    rss = process.memory_info().rss / 2**20
    rows.append((q, hit, round(ms, 4), round(index_ms, 4), rss, *docs))

# В macOS пиковый RSS с начала процесса измеряется в байтах
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
name = args.model + ("_mmap" if args.mmap else "") + f"_{args.threads}"
if args.test:
    name += f"_{args.test}"
with open(f"{name}.csv", "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["query_id", "hit", "ms", "index_ms", "rss_mib",
                     "top1", "top2", "top3", "top4", "top5"])
    writer.writerows(rows)

hits = sum(row[1] for row in rows)
p50, p95 = np.percentile([row[2] for row in rows], [50, 95])
index_p50 = np.median([row[3] for row in rows])
max_rss = max(row[4] for row in rows)
print(f"{name}: Hit@5 = {hits}/{len(rows)} ({hits / len(rows):.2%})")
print(f"p50 = {p50:.2f} мс, p95 = {p95:.2f} мс")
print(f"p50 поиска по индексу: {index_p50:.2f} мс")
print(f"Модель: {size / 2**20:.2f} МиБ")
print(f"Макс. RSS после запросов: {max_rss:.1f} МиБ, пик за весь запуск: {peak:.1f} МиБ")
