"""Destilacion de conocimiento del Nivel 3 (ReID): DINOv2-Small -> MobileNetV3-Small.

Extrae recortes de personas de los clips en `corpus/` usando `Yolo11Detector`,
calcula los embeddings objetivo (N, 384) L2-normalizados con el Teacher
(`facebook/dinov2-small` via `ReIdentificador`), entrena `StudentReID`
(MobileNetV3-Small + proyeccion lineal 576->384 + L2) minimizando la perdida
coseno y exporta el modelo compilado con `torch.jit.trace` para inferencia en
CPU sin depender de `transformers` ni `onnxruntime`.

Uso:
  python -m core.loop.distill_reid
  python -m core.loop.distill_reid --epochs 35 --max-recortes 1500
"""

from __future__ import annotations

import argparse
import copy
import gc
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from core.cascade.catalog.index import cargar_indice
from core.cascade.config import CascadeConfig, load_cascade_config
from core.perception.detector import YOLO11_SEG, Yolo11Detector
from core.perception.reid import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    REID_IMG_SIZE,
    ReIdConfig,
    ReIdentificador,
)

TEACHER_MODELO = "facebook/dinov2-small"


class StudentReID(nn.Module):
    """Modelo alumno compacto: MobileNetV3-Small + Linear(576, 384) + norm L2."""

    def __init__(self, embed_dim: int = 384, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Linear(576, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        emb = self.proj(feat)
        return F.normalize(emb, p=2, dim=1)


class _RecorteDataset(Dataset):
    """Dataset en memoria con recortes uint8 y embeddings objetivo del Teacher."""

    def __init__(self, recortes: list[np.ndarray], targets: np.ndarray,
                 imgsz: int = REID_IMG_SIZE) -> None:
        self.recortes = recortes
        self.targets = torch.from_numpy(targets.astype(np.float32, copy=False))
        self.tf = transforms.Compose([
            transforms.Resize((imgsz, imgsz), antialias=True),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.recortes)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        arr = np.ascontiguousarray(self.recortes[idx])
        img = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        return self.tf(img), self.targets[idx]


def _resolver_dispositivos(device_arg: str) -> tuple[str, torch.device]:
    """Devuelve (device_str para detector/reid, torch.device para entrenamiento)."""
    if not device_arg:
        use_cuda = torch.cuda.is_available()
        return ("0" if use_cuda else "cpu"), torch.device("cuda:0" if use_cuda else "cpu")
    if device_arg == "cpu":
        return "cpu", torch.device("cpu")
    if device_arg.startswith("cuda"):
        idx = device_arg.split(":", 1)[1] if ":" in device_arg else "0"
        return idx, torch.device(f"cuda:{idx}")
    return device_arg, torch.device(f"cuda:{device_arg}")


def _listar_videos(cfg: CascadeConfig, max_clips: int, solo: str) -> list[tuple[str, Path]]:
    """Lista pares (clip_id, ruta) desde metadata.json o raw/ como respaldo."""
    clips = cargar_indice(cfg.corpus_dir)
    if clips:
        pares = [(c.clip_id, cfg.raw_dir / c.filename) for c in clips]
    else:
        pares = [(p.stem, p) for p in sorted(cfg.raw_dir.glob("*.mp4"))]
    pares = [(cid, p) for cid, p in pares if p.exists()]
    if solo:
        pares = [(cid, p) for cid, p in pares if solo in cid]
    if max_clips:
        pares = pares[:max_clips]
    return pares


def extraer_recortes(
    cfg: CascadeConfig,
    device_str: str,
    max_clips: int = 0,
    solo: str = "",
    max_frames: int = 0,
    stride: int = 5,
    max_recortes: int = 1500,
) -> tuple[list[np.ndarray], list[str]]:
    """Extrae recortes de personas de `corpus/` usando `Yolo11Detector`."""
    videos = _listar_videos(cfg, max_clips=max_clips, solo=solo)
    if not videos:
        raise RuntimeError(f"No se encontraron clips en {cfg.raw_dir}")

    pesos = cfg.person.pesos or YOLO11_SEG[0]
    detector = Yolo11Detector(
        pesos=pesos,
        imgsz=cfg.person.imgsz,
        conf=cfg.person.conf,
        iou=cfg.person.iou,
        device=device_str,
    )
    recortador = ReIdentificador(ReIdConfig(modelo=TEACHER_MODELO), device="cpu")
    prompts = list(cfg.person.prompts)

    recortes: list[np.ndarray] = []
    clip_ids: list[str] = []

    for clip_id, ruta in videos:
        cap = cv2.VideoCapture(str(ruta))
        if not cap.isOpened():
            continue
        frame_idx = 0
        try:
            while True:
                if max_frames and frame_idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % max(1, stride) == 0:
                    for det in detector.detect(frame, prompts):
                        sub = recortador._recorte(frame, det)
                        if sub is None:
                            continue
                        recortes.append(sub.copy())
                        clip_ids.append(clip_id)
                frame_idx += 1
        finally:
            cap.release()

    del detector, recortador
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if max_recortes > 0 and len(recortes) > max_recortes:
        idx = np.linspace(0, len(recortes) - 1, max_recortes, dtype=int)
        recortes = [recortes[i] for i in idx]
        clip_ids = [clip_ids[i] for i in idx]
        gc.collect()

    return recortes, clip_ids


def calcular_embeddings_teacher(
    recortes: list[np.ndarray],
    device_str: str,
    lote: int = 32,
) -> np.ndarray:
    """Calcula embeddings (N, 384) L2-normalizados con el Teacher DINOv2-Small."""
    teacher = ReIdentificador(ReIdConfig(modelo=TEACHER_MODELO), device=device_str)
    bloques = [
        teacher._embeber(recortes[i : i + lote])
        for i in range(0, len(recortes), lote)
    ]
    embeddings = np.concatenate(bloques, axis=0).astype(np.float32, copy=False)

    del teacher, bloques
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return embeddings


def _split_indices(clip_ids: list[str], val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Divide en train/val por clip si hay >=2 clips, o aleatorio si hay uno solo."""
    rng = random.Random(seed)
    n = len(clip_ids)
    unicos = sorted(set(clip_ids))
    if len(unicos) >= 2:
        rng.shuffle(unicos)
        n_val_clips = max(1, int(round(len(unicos) * val_frac)))
        if n_val_clips >= len(unicos):
            n_val_clips = len(unicos) - 1
        val_clips = set(unicos[:n_val_clips])
        train_idx = [i for i, cid in enumerate(clip_ids) if cid not in val_clips]
        val_idx = [i for i, cid in enumerate(clip_ids) if cid in val_clips]
        if train_idx and val_idx:
            return train_idx, val_idx

    indices = list(range(n))
    rng.shuffle(indices)
    n_val = max(1, int(round(n * val_frac))) if n > 1 else 0
    if n_val >= n:
        n_val = n - 1
    return indices[n_val:], indices[:n_val]


def _evaluar_coseno(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Similitud coseno media entre predicciones del alumno y embeddings del Teacher."""
    model.eval()
    suma_cos = 0.0
    total = 0
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            suma_cos += float(F.cosine_similarity(pred, yb, dim=1).sum().item())
            total += xb.size(0)
    return suma_cos / max(1, total)


def entrenar_student(
    train_recortes: list[np.ndarray],
    train_targets: np.ndarray,
    val_recortes: list[np.ndarray],
    val_targets: np.ndarray,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
    pretrained: bool = False,
) -> tuple[StudentReID, float]:
    """Entrena StudentReID minimizando 1 - F.cosine_similarity."""
    train_ds = _RecorteDataset(train_recortes, train_targets)
    val_ds = _RecorteDataset(val_recortes, val_targets)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False
    )

    model = StudentReID(
        embed_dim=train_targets.shape[1], pretrained=pretrained
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_cos = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = (1.0 - F.cosine_similarity(pred, yb, dim=1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.size(0)
            n_samples += xb.size(0)

        scheduler.step()
        train_loss = total_loss / max(1, n_samples)
        val_cos = _evaluar_coseno(model, val_loader, device) if len(val_ds) else 1.0 - train_loss
        if val_cos > best_cos:
            best_cos = val_cos
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | val_cos={val_cos:.4f}",
            flush=True,
        )

    model.load_state_dict(best_state)
    return model.to("cpu").eval(), best_cos


def exportar_torchscript(model: StudentReID, salida: Path) -> Path:
    """Exporta `StudentReID` trazado y congelado para inferencia rapida en CPU."""
    model_cpu = model.to("cpu").eval()
    ejemplo = torch.randn(1, 3, REID_IMG_SIZE, REID_IMG_SIZE)
    with torch.inference_mode():
        traced = torch.jit.trace(model_cpu, ejemplo)
        frozen = torch.jit.freeze(traced)
    salida.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(frozen, str(salida))
    return salida


def benchmark_student(
    ruta_ts: Path,
    val_recortes: list[np.ndarray],
    teacher_val_embs: np.ndarray,
    warmup: int = 5,
    max_latencia: int = 100,
    lote: int = 64,
) -> dict[str, float]:
    """Mide tamano en disco, latencia CPU por recorte y similitud coseno vs Teacher."""
    peso_mb = ruta_ts.stat().st_size / (1024 * 1024)
    student_reid = ReIdentificador(ReIdConfig(modelo=str(ruta_ts)), device="cpu")

    muestras_lat = val_recortes[:max_latencia]
    for r in muestras_lat[:min(warmup, len(muestras_lat))]:
        student_reid._embeber([r])

    t0 = time.perf_counter_ns()
    for r in muestras_lat:
        student_reid._embeber([r])
    total_ms = (time.perf_counter_ns() - t0) / 1e6
    ms_por_recorte = total_ms / max(1, len(muestras_lat))

    bloques = [
        student_reid._embeber(val_recortes[i : i + lote])
        for i in range(0, len(val_recortes), lote)
    ]
    student_embs = np.concatenate(bloques, axis=0)
    cos_sim_media = float(np.mean(np.sum(student_embs * teacher_val_embs, axis=1)))

    print("\n=== Benchmark StudentReID (TorchScript CPU) ===")
    print(f"Archivo:               {ruta_ts}")
    print(f"Peso en disco:         {peso_mb:.2f} MB")
    print(f"Latencia CPU promedio: {ms_por_recorte:.2f} ms/recorte (n={len(muestras_lat)})")
    print(f"Similitud coseno media vs Teacher ({TEACHER_MODELO}): {cos_sim_media:.4f}")
    return {
        "peso_mb": peso_mb,
        "ms_por_recorte_cpu": ms_por_recorte,
        "similitud_coseno_media": cos_sim_media,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Destilacion ReID: DINOv2-Small -> MobileNetV3-Small")
    ap.add_argument("--clips", type=int, default=0, help="limitar a los primeros N clips")
    ap.add_argument("--solo", default="", help="filtrar clips cuyo id contenga este texto")
    ap.add_argument("--max-frames", type=int, default=0, help="tope de frames por clip")
    ap.add_argument("--stride", type=int, default=5, help="muestrear 1 cada N frames")
    ap.add_argument(
        "--max-recortes",
        type=int,
        default=1500,
        help="tope total de recortes (submuestreo uniforme si hay mas)",
    )
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument(
        "--pretrained",
        action="store_true",
        help="descargar pesos ImageNet de MobileNetV3-Small (requiere internet)",
    )
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default="", help="cpu, 0, cuda:0 (vacio = auto)")
    ap.add_argument("--salida", type=Path, default=None, help="ruta de salida .pt TorchScript")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_cascade_config()
    cv2.setNumThreads(cfg.cv_num_threads)
    device_str, train_device = _resolver_dispositivos(args.device)
    salida = args.salida or (cfg.results_dir / "student_reid_ts.pt")

    print(f"[1/4] Extrayendo recortes de {cfg.raw_dir} con Yolo11Detector (device={device_str})...")
    recortes, clip_ids = extraer_recortes(
        cfg,
        device_str=device_str,
        max_clips=args.clips,
        solo=args.solo,
        max_frames=args.max_frames,
        stride=args.stride,
        max_recortes=args.max_recortes,
    )
    if len(recortes) < 2:
        print(f"ABORTA: recortes insuficientes ({len(recortes)})")
        return 1
    print(f"      Recortes extraidos: {len(recortes)} ({len(set(clip_ids))} clip(s))")

    print(f"[2/4] Calculando embeddings objetivo con {TEACHER_MODELO}...")
    embeddings = calcular_embeddings_teacher(recortes, device_str=device_str, lote=args.batch_size)
    gc.collect()
    print(f"      Embeddings calculados: {embeddings.shape} {embeddings.dtype}")

    train_idx, val_idx = _split_indices(clip_ids, val_frac=args.val_frac, seed=args.seed)
    train_recortes = [recortes[i] for i in train_idx]
    val_recortes = [recortes[i] for i in val_idx]
    train_targets = embeddings[train_idx]
    val_targets = embeddings[val_idx]
    del recortes, embeddings, clip_ids
    gc.collect()

    print(f"[3/4] Entrenando StudentReID en {train_device} (train={len(train_idx)}, val={len(val_idx)})...")
    student, _ = entrenar_student(
        train_recortes,
        train_targets,
        val_recortes,
        val_targets,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=train_device,
        pretrained=args.pretrained,
    )
    del train_recortes, train_targets
    gc.collect()

    print(f"[4/4] Exportando TorchScript CPU a {salida}...")
    exportar_torchscript(student, salida)
    benchmark_student(salida, val_recortes, val_targets, lote=args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
