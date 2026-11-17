import { CLASS_CATALOG } from "./data/catalog";

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const ACCEPTED_IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

export function validateImageFile(file: File): string | null {
  if (!ACCEPTED_IMAGE_TYPES.has(file.type)) {
    return "Usa una imagen JPG, PNG o WebP.";
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return "La imagen supera el límite de 10 MB.";
  }
  return null;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatFileType(type: string): string {
  const subtype = type.split("/")[1] ?? "";
  return subtype ? subtype.toUpperCase() : "IMAGEN";
}

export function translateClassName(name: string): string {
  const entry = CLASS_CATALOG.find((item) => item.modelName === name);
  return entry ? entry.label : name;
}
