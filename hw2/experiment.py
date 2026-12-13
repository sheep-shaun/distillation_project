import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import psutil
import pyarrow.parquet as pq
import torch
from torch.ao.quantization import quantize_dynamic
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

MODEL = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DATA_REVISION = "807ad9cf7faa4a35149a8c26d9f4033547aa9a19"
DATA = Path("data")
BATCH = 16


def read_data(name):
    path = DATA / f"{name}.parquet"
    if not path.exists():
        url = f"https://huggingface.co/datasets/mteb/RuBQRetrieval/resolve/{DATA_REVISION}"
        urlretrieve(f"{url}/{name}/test-00000-of-00001.parquet", path)
    return pq.read_table(path, use_threads=False).to_pydict()


@torch.inference_mode()
def encode(texts, max_length):
    inputs = tokenizer(texts, max_length=max_length, truncation=True, padding=True,
                       return_tensors="pt")
    # В BGE-M3 вектор первого токена последнего слоя представляет весь текст
    cls = model(**inputs).last_hidden_state[:, 0]
    return normalize(cls, dim=1)


def build_index():
    corpus = read_data("corpus")
    texts = dict(zip(corpus["_id"], corpus["text"]))

    # Сортируем по длине, чтобы уменьшить padding
    ids = list(texts)
    lengths = {}
    for i in range(0, len(ids), 512):
        part = ids[i:i + 512]
        tokens = tokenizer([texts[j] for j in part], truncation=True, max_length=256)
        lengths.update(zip(part, map(len, tokens["input_ids"])))
    ids.sort(key=lengths.get)

    start = perf_counter()
    index = np.empty((len(ids), 1024), dtype=np.float32)
    for i in range(0, len(ids), BATCH):
        batch = [texts[j] for j in ids[i:i + BATCH]]
        index[i:i + BATCH] = encode(batch, 256).numpy()
        done = i + len(batch)
        if done % 2000 == 0 or done == len(ids):
            print(f"{done}/{len(ids)} абзацев за {perf_counter() - start:.1f} с")

    # Сохраняем ID в том же порядке, что и строки индекса
    np.savez(DATA / "index.npz", ids=ids, vectors=index)


def prepare_models():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.save_pretrained(DATA / "tokenizer")
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=False,
                                      add_pooling_layer=False).eval()
    # Сохраняем FP32 до квантизации, так как inplace=True изменит исходную модель
    torch.save(model, DATA / "fp32.pt")

    # В каждом блоке квантизуем четыре проекции внимания и два линейных слоя FFN
    # Веса квантизуем один раз, активации - при каждом вызове слоя
    quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    torch.save(model, DATA / "int8.pt")


def benchmark(mode):
    queries = read_data("queries")
    qrels = read_data("qrels")
    answers = defaultdict(set)
    for q, doc, score in zip(qrels["query-id"], qrels["corpus-id"], qrels["score"]):
        if score > 0:
            answers[q].add(doc)

    # Для обеих моделей используем один индекс FP32, меняется только кодирование вопроса
    with np.load(DATA / "index.npz") as data:
        ids = data["ids"].tolist()
        index = torch.from_numpy(data["vectors"])

    def search(question):
        vector = encode([question], 64)[0]
        # Для нормированных векторов скалярное произведение равно косинусному сходству
        top = (index @ vector).topk(5).indices.tolist()
        return [ids[i] for i in top]

    # Прогреваем модель на первых 20 вопросах, затем замеряем все вопросы с начала
    for question in queries["text"][:20]:
        search(question)

    process = psutil.Process()
    rows = []
    for q, question in zip(queries["_id"], queries["text"]):
        start = perf_counter()
        top = search(question)
        ms = (perf_counter() - start) * 1000

        # Для Hit@5 достаточно одного правильного абзаца в пятерке
        hit = int(bool(answers[q].intersection(top)))
        rss = process.memory_info().rss / 2**20
        rows.append((q, hit, round(ms, 4), rss, *top))

    with open(f"{mode}.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["query_id", "hit", "ms", "rss_mib", "top1", "top2", "top3", "top4", "top5"])
        writer.writerows(rows)

    size = (DATA / f"{mode}.pt").stat().st_size / 2**20
    hits = sum(row[1] for row in rows)
    p50, p95 = np.percentile([row[2] for row in rows], [50, 95])
    # Берем максимум среди замеров памяти после запросов, без этапа загрузки модели
    max_rss = max(row[3] for row in rows)
    print(f"{mode}: Hit@5 = {hits}/{len(rows)} ({hits / len(rows):.2%})")
    print(f"p50 = {p50:.2f} мс, p95 = {p95:.2f} мс")
    print(f"Модель: {size:.2f} МиБ, максимальный RSS после запросов: {max_rss:.1f} МиБ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["quantize", "index", "fp32", "int8"])
    mode = parser.parse_args().mode

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "qnnpack"
    DATA.mkdir(exist_ok=True)

    if mode == "quantize":
        prepare_models()
    else:
        name = "fp32" if mode == "index" else mode
        tokenizer = AutoTokenizer.from_pretrained(DATA / "tokenizer")
        # Загружаем только свои модели, сохраненные командой quantize
        model = torch.load(DATA / f"{name}.pt", map_location="cpu", weights_only=False).eval()
        if mode == "index":
            build_index()
        else:
            benchmark(mode)
