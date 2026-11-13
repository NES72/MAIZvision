from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Union

import torch
from PIL import Image
from torch import nn

try:
    from maizevision import build_eval_transform, build_model
except ModuleNotFoundError:
    from ..maizevision import build_eval_transform, build_model

ImageInput = Union[str, Path, Image.Image]


@dataclass(frozen=True)
class Prediction:
    class_id: int
    class_name: str
    confidence: float
    probabilities: tuple[float, ...]


class MaizeClassifier:
    def __init__(
        self,
        model: nn.Module,
        class_names: Sequence[str],
        image_size: int,
        transform: Callable[[Image.Image], torch.Tensor],
        device: torch.device,
    ):
        self.model = model
        self.class_names = tuple(class_names)
        self.image_size = image_size
        self.device = device
        self._transform = transform

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        threads: int | None = 4,
    ) -> "MaizeClassifier":
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("El checkpoint no contiene model_state_dict")

        class_names = checkpoint.get("class_names")
        if not isinstance(class_names, (list, tuple)) or not class_names:
            raise ValueError("El checkpoint no contiene una lista de clases valida")
        class_names = tuple(str(name) for name in class_names)
        if len(set(class_names)) != len(class_names):
            raise ValueError("Los nombres de clase del checkpoint estan duplicados")

        image_size = int(checkpoint.get("image_size", 224))
        if image_size <= 0:
            raise ValueError("image_size del checkpoint debe ser mayor que cero")

        if threads is not None:
            if threads <= 0:
                raise ValueError("threads debe ser mayor que cero")
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        resolved_device = torch.device(device)
        model = build_model(pretrained=False, num_classes=len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(resolved_device)
        model.eval()

        transform = build_eval_transform(image_size)
        return cls(
            model=model,
            class_names=class_names,
            image_size=image_size,
            transform=transform,
            device=resolved_device,
        )

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def predict(self, image: ImageInput) -> Prediction:
        return self.predict_batch([image], batch_size=1)[0]

    def predict_paths(self, paths: Sequence[str | Path], batch_size: int = 8) -> list[Prediction]:
        return self.predict_batch(list(paths), batch_size=batch_size)

    def predict_batch(self, images: Sequence[ImageInput], batch_size: int = 8) -> list[Prediction]:
        if batch_size <= 0:
            raise ValueError("batch_size debe ser mayor que cero")

        image_list = list(images)
        if not image_list:
            return []

        predictions: list[Prediction] = []
        with torch.inference_mode():
            for start in range(0, len(image_list), batch_size):
                batch = image_list[start : start + batch_size]
                inputs = torch.stack([self._prepare_image(image) for image in batch]).to(self.device)
                logits = self.model(inputs)
                probabilities = torch.softmax(logits, dim=1).detach().cpu()
                class_ids = probabilities.argmax(dim=1)
                for class_id, row in zip(class_ids.tolist(), probabilities.tolist()):
                    probabilities_tuple = tuple(float(value) for value in row)
                    predictions.append(
                        Prediction(
                            class_id=int(class_id),
                            class_name=self.class_names[int(class_id)],
                            confidence=probabilities_tuple[int(class_id)],
                            probabilities=probabilities_tuple,
                        )
                    )
        return predictions

    def _prepare_image(self, image: ImageInput) -> torch.Tensor:
        if isinstance(image, Image.Image):
            return self._transform(image.convert("RGB"))
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                return self._transform(opened.convert("RGB"))
        raise TypeError(f"Tipo de imagen no soportado: {type(image)!r}")


def load_classifier(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    threads: int | None = 4,
) -> MaizeClassifier:
    return MaizeClassifier.from_checkpoint(checkpoint_path, device=device, threads=threads)
