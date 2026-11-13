from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "python/config/yolo11n.yaml"


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_paths(cfg: dict) -> dict:
    out = dict(cfg)
    out["model"] = str(ROOT / cfg["model"]) if not Path(cfg["model"]).is_absolute() else cfg["model"]
    out["data"] = str(ROOT / cfg["data"]) if not Path(cfg["data"]).is_absolute() else cfg["data"]
    out["project"] = str(ROOT / cfg["project"]) if not Path(cfg["project"]).is_absolute() else cfg["project"]
    return out


def check_paths(cfg: dict) -> None:
    model_path = Path(cfg["model"])
    data_path = Path(cfg["data"])
    if not model_path.exists():
        raise FileNotFoundError(f"No existe el modelo: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"No existe el dataset YAML: {data_path}")
    if model_path.stat().st_size == 0:
        raise ValueError("El archivo de pesos está vacío")


def unique_run_dir(project: Path, name: str) -> Path:
    out_dir = project / name
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir
    index = 2
    while True:
        candidate = project / f"{name}{index}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        index += 1


def save_params(cfg: dict) -> Path:
    project = Path(cfg["project"])
    out_dir = unique_run_dir(project, cfg["name"])
    params_path = out_dir / "params.json"
    params_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return params_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Configuración y entrenamiento YOLO11n")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", default=None)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--name", default=None)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    cfg = resolve_paths(cfg)

    overrides = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "patience": args.patience,
        "seed": args.seed,
        "name": args.name,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value

    check_paths(cfg)

    print("Configuración YOLO11n:")
    print(json.dumps(cfg, indent=2, ensure_ascii=False))

    model = YOLO(cfg["model"])
    print(f"Clases del modelo preentrenado: {len(model.names)}")
    print("Comprobación OK: pesos cargados y rutas validadas.")

    if args.check_only:
        print("Modo check-only: no se inició entrenamiento.")
        return 0

    if not args.train:
        print("No se indicó --train. Modo comprobación: no se inició entrenamiento.")
        return 0

    params_path = save_params(cfg)
    print(f"Parámetros guardados en: {params_path}")

    try:
        model.train(
            data=cfg["data"],
            epochs=cfg["epochs"],
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            workers=cfg["workers"],
            device=cfg["device"],
            patience=cfg["patience"],
            seed=cfg["seed"],
            name=cfg["name"],
            project=cfg["project"],
            save=cfg["save"],
            plots=cfg["plots"],
            verbose=cfg["verbose"],
        )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print("ERROR: falta de memoria durante el entrenamiento.", file=sys.stderr)
            return 1
        raise

    print("Entrenamiento completado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
