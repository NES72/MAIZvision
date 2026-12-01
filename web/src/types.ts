import type { IconName } from "./components/Icon";

export type ViewId =
  | "inicio"
  | "analisis"
  | "camara"
  | "resultados"
  | "historial"
  | "procesamiento"
  | "estadisticas"
  | "configuracion";

export type ModalityId = "sequential" | "openmp" | "mpi" | "hybrid";

export interface NavItem {
  id: ViewId;
  label: string;
  icon: IconName;
  description: string;
}

export interface ModuleItem extends NavItem {
  eyebrow: string;
  status: string;
  tone: "ready" | "pending" | "neutral";
}

export interface SelectedImage {
  file: File;
  url: string;
  name: string;
  size: number;
  type: string;
}

export interface AppSettings {
  apiBaseUrl: string;
  defaultModality: ModalityId;
  reducedMotion: boolean;
}

export interface ToastMessage {
  id: number;
  message: string;
  tone: "success" | "error" | "info";
}

export interface ClassProbability {
  className: string;
  probability: number;
}

export interface AnalysisResponse {
  bbox?: [number, number, number, number] | null;
  valid: boolean;
  reason: string;
  classId: number;
  className: string;
  confidence: number;
  probabilities: ClassProbability[];
  mode: ModalityId;
  workMs: number;
  wallMs: number;
  modelLoadMs: number;
  ranks: number;
  filename: string;
}

export interface BackendHealth {
  status: string;
  service: string;
  version: string;
  timestampUtc: string;
  model: { available: boolean; path: string; bytes: number };
  binaries: {
    available: boolean;
    directory: string;
    items: Record<string, boolean>;
  };
  mpi: {
    available: boolean;
    mpirunAvailable: boolean;
    hostfile: string;
    ranks: number;
    hosts: string[];
  };
  uploadDir: { available: boolean; path: string };
  runtime: {
    hostname: string;
    maxImageBytes: number;
    timeoutSeconds: number;
  };
}

export type AnalysisSource = "file" | "camera";

export interface AnalysisRecord {
  id: string;
  createdAt: string;
  source: AnalysisSource;
  filename: string;
  valid: boolean;
  reason: string;
  mode: ModalityId;
  classId: number;
  className: string;
  confidence: number;
  probabilities: ClassProbability[];
  workMs: number;
  wallMs: number;
  modelLoadMs: number;
  ranks: number;
  thumbnail?: Blob;
}

export interface ComparisonRow {
  mode: ModalityId;
  status: "ok" | "error";
  classId?: number;
  className?: string;
  confidence?: number;
  workMs?: number;
  wallMs?: number;
  modelLoadMs?: number;
  ranks?: number;
  error?: string;
}
