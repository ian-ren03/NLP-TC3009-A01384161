import argparse
import hashlib
import os
import random
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import (
    PAD_IDX,
    BucketSampler,
    NMTDataset,
    build_vocab,
    collate_fn,
)
from src.eval_utils import (
    evaluate_on_test,
    plot_attention_heatmap,
    plot_learning_curves,
    train_transformer,
)
from src.persist import load_experiment
from src.transformer import (
    MODEL_B_CONFIG,
    MODEL_C_CONFIG,
    Transformer,
    count_trainable_parameters,
)


def load_splits(data_file="spa.txt", seed=23):
    if not os.path.exists(data_file):
        url = "https://www.manythings.org/anki/spa-eng.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open("spa-eng.zip", "wb") as out:
            out.write(resp.read())
        with zipfile.ZipFile("spa-eng.zip", "r") as zf:
            zf.extractall(".")

    with open(data_file, "r", encoding="utf-8") as f:
        raw_pairs = [line.strip().split("\t")[:2] for line in f if "\t" in line]

    filtered_pairs = [
        (en, es)
        for en, es in raw_pairs
        if 8 <= len(en.split()) <= 120 and len(es.split()) <= 120
    ]

    rng = random.Random(seed)
    rng.shuffle(filtered_pairs)

    n = len(filtered_pairs)
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)

    train_pairs = filtered_pairs[:n_train]
    val_pairs = filtered_pairs[n_train : n_train + n_val]
    test_pairs = filtered_pairs[n_train + n_val :]

    test_hash = hashlib.sha256("\n".join([p[0] for p in test_pairs]).encode()).hexdigest()[:12]
    print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)} | Test: {len(test_pairs)}")
    print(f"SHA-256 Test Audit ID: {test_hash}")
    return train_pairs, val_pairs, test_pairs


def parse_args():
    parser = argparse.ArgumentParser(description="Entrenamiento y evaluacion de Modelos B y C")
    parser.add_argument("--model", choices=["b", "c"], required=True, help="Modelo a entrenar: b o c")
    parser.add_argument("--epochs", type=int, default=None, help="Numero de epocas")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamano de lote")
    parser.add_argument("--pre-ln", action="store_true", help="Activar Pre-LN en lugar de Post-LN")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Carpeta de checkpoints")
    parser.add_argument("--figures-dir", type=str, default="figures", help="Carpeta de graficas")
    parser.add_argument("--results-dir", type=str, default="results", help="Carpeta de metricas")
    return parser.parse_args()


def main():
    args = parse_args()

    seed = 23
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}")
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    train_pairs, val_pairs, test_pairs = load_splits(seed=seed)

    eng_word2idx = build_vocab([en for en, _ in train_pairs], min_freq=2, max_size=20000)
    spa_word2idx = build_vocab([es for _, es in train_pairs], min_freq=2, max_size=20000)
    spa_idx2word = {v: k for k, v in spa_word2idx.items()}
    print(f"Vocab EN: {len(eng_word2idx)} | Vocab ES: {len(spa_word2idx)}")

    train_ds = NMTDataset(train_pairs, eng_word2idx, spa_word2idx)
    val_ds = NMTDataset(val_pairs, eng_word2idx, spa_word2idx)
    test_ds = NMTDataset(test_pairs, eng_word2idx, spa_word2idx)

    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketSampler([len(s) for s in train_ds.src], batch_size=args.batch_size, shuffle=True),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=BucketSampler([len(s) for s in val_ds.src], batch_size=args.batch_size, shuffle=False),
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_sampler=BucketSampler([len(s) for s in test_ds.src], batch_size=args.batch_size, shuffle=False),
        collate_fn=collate_fn,
    )

    if args.model == "b":
        cfg = MODEL_B_CONFIG
        epochs = args.epochs if args.epochs is not None else 25
        lr = args.lr if args.lr is not None else 1e-3
        tag = "modelo_b"
        label = "Modelo B (Transformer Compacto)"
    else:
        cfg = MODEL_C_CONFIG
        epochs = args.epochs if args.epochs is not None else 20
        lr = args.lr if args.lr is not None else 1e-4
        tag = "modelo_c"
        label = "Modelo C (Transformer Base)"

    model = Transformer(
        src_vocab_size=len(eng_word2idx),
        tgt_vocab_size=len(spa_word2idx),
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        max_seq_len=cfg["max_seq_len"],
        pad_idx=PAD_IDX,
        pre_ln=args.pre_ln,
    ).to(device)

    print("Configuracion:", cfg)
    print("PositionalEmbedding.pe:", tuple(model.pos_embedding.pe.shape))
    print(f"Parametros entrenables: {count_trainable_parameters(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
        if args.model == "b"
        else None
    )

    history = train_transformer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        epochs=epochs,
        model_name=cfg["name"],
        save_dir=args.save_dir,
        device=device,
        grad_clip=1.0,
        patience=None,
        use_amp=True,
        scheduler=scheduler,
    )

    plot_learning_curves(
        history,
        title=f"{label}: Train vs. Validation Loss",
        save_path=os.path.join(args.figures_dir, f"{tag}_curvas.png"),
    )

    model, _ = load_experiment(model, f"{cfg['name']}_best", args.save_dir, device=device)
    summary, _ = evaluate_on_test(
        model=model,
        model_name=cfg["name"],
        test_loader=test_loader,
        test_pairs=test_pairs,
        eng_word2idx=eng_word2idx,
        spa_word2idx=spa_word2idx,
        history=history,
        device=device,
        train_pairs=train_pairs,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        max_len=64,
    )

    print(f"\n=== Resumen Test {label} ===")
    for k, v in summary.items():
        if k not in ("history", "qualitative_examples"):
            print(f"  {k}: {v}")

    ej_heatmap = summary["qualitative_examples"][0]
    pred_hm = plot_attention_heatmap(
        model=model,
        sentence_en=ej_heatmap["src_en"],
        eng_word2idx=eng_word2idx,
        spa_idx2word=spa_idx2word,
        device=device,
        title=f"{label}: Pesos de Cross-Attention",
        save_path=os.path.join(args.figures_dir, f"{tag}_atencion.png"),
    )
    print("Traduccion visualizada:", pred_hm)


if __name__ == "__main__":
    main()
