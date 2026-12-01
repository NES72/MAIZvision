import type { AnalysisResponse, BackendHealth, ClassProbability, ModalityId } from "../types";

const DEFAULT_TIMEOUT_MS = 120000;

export interface HealthCheckResult {
  ok: boolean;
  message: string;
}

interface AnalysisPayload {
  leaf_roi_verified?: boolean;
  bbox?: [number, number, number, number] | null;
  valid?: boolean;
  reason?: string;
  class_id: number;
  class_name: string;
  confidence: number;
  probabilities: Array<{ class_name: string; probability: number }>;
  mode: ModalityId;
  work_ms: number;
  wall_ms: number;
  model_load_ms: number;
  ranks: number;
  filename: string;
}

interface HealthPayload {
  status: string;
  service: string;
  version: string;
  timestamp_utc: string;
  model: { available: boolean; path: string; bytes: number };
  binaries: { available: boolean; directory: string; items: Record<string, boolean> };
  mpi: {
    available: boolean;
    mpirun_available: boolean;
    hostfile: string;
    ranks: number;
    hosts: string[];
  };
  upload_dir: { available: boolean; path: string };
  runtime: { hostname: string; max_image_bytes: number; timeout_seconds: number };
}

const mapAnalysis = (payload: AnalysisPayload): AnalysisResponse => ({
  bbox: payload.bbox ?? null,
  valid: payload.valid ?? true,
  reason: payload.reason ?? "ok",
  classId: payload.class_id,
  className: payload.class_name,
  confidence: payload.confidence,
  probabilities: (payload.valid === false ? [] : payload.probabilities).map<ClassProbability>((probability) => ({
    className: probability.class_name,
    probability: probability.probability,
  })),
  mode: payload.mode,
  workMs: payload.work_ms,
  wallMs: payload.wall_ms,
  modelLoadMs: payload.model_load_ms,
  ranks: payload.ranks,
  filename: payload.filename,
});

const mapHealth = (payload: HealthPayload): BackendHealth => ({
  status: payload.status,
  service: payload.service,
  version: payload.version,
  timestampUtc: payload.timestamp_utc,
  model: payload.model,
  binaries: payload.binaries,
  mpi: {
    available: payload.mpi.available,
    mpirunAvailable: payload.mpi.mpirun_available,
    hostfile: payload.mpi.hostfile,
    ranks: payload.mpi.ranks,
    hosts: payload.mpi.hosts,
  },
  uploadDir: payload.upload_dir,
  runtime: {
    hostname: payload.runtime.hostname,
    maxImageBytes: payload.runtime.max_image_bytes,
    timeoutSeconds: payload.runtime.timeout_seconds,
  },
});

const joinUrl = (baseUrl: string, path: string): string =>
  `${baseUrl.trim().replace(/\/+$/, "")}${path}`;

const parseErrorMessage = async (response: Response): Promise<string> => {
  try {
    const payload = (await response.json()) as { error?: string };
    if (payload && typeof payload.error === "string" && payload.error.length > 0) {
      return payload.error;
    }
  } catch {
    // La respuesta no era JSON; se usa el mensaje genérico.
  }
  return `El backend respondió con estado HTTP ${response.status}.`;
};

const networkError = (baseUrl: string): Error =>
  new Error(
    `No se pudo contactar con el backend en ${baseUrl}. Revisa que el servicio esté activo y que la URL sea correcta.`,
  );

const withTimeout = (signal: AbortSignal | undefined, timeoutMs: number) => {  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      controller.abort();
    } else {
      signal.addEventListener("abort", onAbort);
    }
  }
  return {
    signal: controller.signal,
    dispose: () => {
      window.clearTimeout(timer);
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
    },
  };
};

export async function fetchBackendHealth(
  baseUrl: string,
  signal?: AbortSignal,
): Promise<BackendHealth> {
  const timeout = withTimeout(signal, 10000);
  try {
    const response = await fetch(joinUrl(baseUrl, "/health"), {
      headers: { Accept: "application/json" },
      signal: timeout.signal,
    });
    if (!response.ok) {
      throw new Error(`El backend respondió con estado HTTP ${response.status}.`);
    }
    return mapHealth((await response.json()) as HealthPayload);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("La consulta al backend excedió el tiempo de espera.");
    }
    if (error instanceof TypeError) {
      throw networkError(baseUrl);
    }
    throw error instanceof Error
      ? error
      : new Error("No se pudo contactar con el backend.");
  } finally {
    timeout.dispose();
  }
}

export async function checkApiHealth(baseUrl: string): Promise<HealthCheckResult> {
  try {
    await fetchBackendHealth(baseUrl);
    return { ok: true, message: "El backend respondió correctamente." };
  } catch (error) {
    return {
      ok: false,
      message:
        error instanceof Error
          ? error.message
          : "No se pudo conectar con el backend HTTP.",
    };
  }
}

export async function requestAnalysis(
  baseUrl: string,
  file: File,
  mode: ModalityId,
  signal?: AbortSignal,
  requireLeafRoi = false,
): Promise<AnalysisResponse> {
  const form = new FormData();
  form.append("image", file, file.name);
  form.append("mode", mode);

  const timeout = withTimeout(signal, DEFAULT_TIMEOUT_MS);
  try {
    const response = await fetch(joinUrl(baseUrl, "/analyze"), {
      method: "POST",
      body: form,
      signal: timeout.signal,
    });
    if (!response.ok) {
      throw new Error(await parseErrorMessage(response));
    }
    const payload = (await response.json()) as AnalysisPayload;
    if (requireLeafRoi && payload.valid !== false && !(payload.leaf_roi_verified === true && payload.bbox?.length === 4)) {
      return mapAnalysis({...payload, valid:false, reason:'detector_unavailable', bbox:null, class_id:-1, class_name:'', confidence:0, probabilities:[]});
    }
    return mapAnalysis(payload);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("El análisis excedió el tiempo de espera del cliente.");
    }
    if (error instanceof TypeError) {
      throw networkError(baseUrl);
    }
    throw error instanceof Error ? error : new Error("El análisis falló.");
  } finally {
    timeout.dispose();
  }
}
