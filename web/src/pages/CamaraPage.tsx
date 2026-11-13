import { useCallback, useEffect, useRef, useState } from "react";
import { MODALITIES } from "../data/catalog";
import { blobToFile } from "../services/image";
import type { AnalysisResponse, AnalysisSource, ModalityId } from "../types";
import { Badge } from "../components/Badge";
import { Icon } from "../components/Icon";
import { PageHeader } from "../components/PageHeader";

interface CamaraPageProps {
  onAnalyze: (
    file: File,
    source: AnalysisSource,
    filename: string,
  ) => Promise<void>;
  onRunCameraAnalysis: (file: File, filename: string) => Promise<AnalysisResponse>;
  analysisStatus: "idle" | "running" | "error";
  analysisError: string | null;
  modality: ModalityId;
  onModalityChange: (modality: ModalityId) => void;
}

type CameraStatus =
  | "idle"
  | "requesting"
  | "active"
  | "denied"
  | "unavailable"
  | "unsupported"
  | "error";

type CycleStatus = "stopped" | "waiting" | "analyzing" | "paused";

interface CapturedShot {
  file: File;
  url: string;
}

interface LatestAnalysis {
  result: AnalysisResponse;
  url: string;
  finishedAt: string;
}

const INTERVAL_OPTIONS = [3, 4, 5, 6];

const captureName = (): string => {
  const now = new Date();
  const stamp = [
    now.getFullYear(),
    String(now.getMonth() + 1).padStart(2, "0"),
    String(now.getDate()).padStart(2, "0"),
    "-",
    String(now.getHours()).padStart(2, "0"),
    String(now.getMinutes()).padStart(2, "0"),
    String(now.getSeconds()).padStart(2, "0"),
  ].join("");
  return `captura-${stamp}.jpg`;
};

const clockTime = (date: Date | null): string => {
  if (!date) {
    return "—";
  }
  return new Intl.DateTimeFormat("es-ES", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(date);
};

export function CamaraPage({
  onAnalyze,
  onRunCameraAnalysis,
  analysisStatus,
  analysisError,
  modality,
  onModalityChange,
}: CamaraPageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cycleTimerRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const pausedRef = useRef(false);
  const stoppedRef = useRef(true);
  const lastUrlRef = useRef<string | null>(null);

  const [status, setStatus] = useState<CameraStatus>("idle");
  const [message, setMessage] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState<string>("");
  const [shot, setShot] = useState<CapturedShot | null>(null);
  const [latest, setLatest] = useState<LatestAnalysis | null>(null);
  const [cycleStatus, setCycleStatus] = useState<CycleStatus>("stopped");
  const [intervalSeconds, setIntervalSeconds] = useState(3);
  const [lastCaptureAt, setLastCaptureAt] = useState<Date | null>(null);
  const [lastAnalysisAt, setLastAnalysisAt] = useState<Date | null>(null);
  const [autoError, setAutoError] = useState<string | null>(null);

  const stopTracks = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const clearCycleTimer = useCallback(() => {
    if (cycleTimerRef.current !== null) {
      window.clearInterval(cycleTimerRef.current);
      cycleTimerRef.current = null;
    }
  }, []);

  useEffect(
    () => () => {
      clearCycleTimer();
      stopTracks();
    },
    [clearCycleTimer, stopTracks],
  );

  useEffect(() => {
    return () => {
      if (lastUrlRef.current) {
        URL.revokeObjectURL(lastUrlRef.current);
      }
    };
  }, []);

  const captureFrame = useCallback(async (): Promise<CapturedShot | null> => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
      return null;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      return null;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.85),
    );
    if (!blob) {
      return null;
    }
    return { file: blobToFile(blob, captureName()), url: URL.createObjectURL(blob) };
  }, []);

  const releaseUrl = useCallback((url: string | null) => {
    if (url) {
      URL.revokeObjectURL(url);
    }
  }, []);

  const analyzeCapture = useCallback(
    async (captured: CapturedShot) => {
      busyRef.current = true;
      setCycleStatus("analyzing");
      setAutoError(null);
      try {
        const result = await onRunCameraAnalysis(captured.file, captured.file.name);
        setLatest((current) => {
          if (current) {
            releaseUrl(current.url);
          }
          return { result, url: captured.url, finishedAt: new Date().toISOString() };
        });
        lastUrlRef.current = captured.url;
        setLastAnalysisAt(new Date());
      } catch (error) {
        setAutoError(
          error instanceof Error ? error.message : "No se pudo completar el análisis.",
        );
        releaseUrl(captured.url);
      } finally {
        busyRef.current = false;
        setCycleStatus(pausedRef.current ? "paused" : "waiting");
      }
    },
    [onRunCameraAnalysis, releaseUrl],
  );

  const cycleTick = useCallback(async () => {
    if (stoppedRef.current) {
      return;
    }
    if (pausedRef.current || busyRef.current) {
      return;
    }
    const captured = await captureFrame();
    if (!captured) {
      return;
    }
    setLastCaptureAt(new Date());
    await analyzeCapture(captured);
  }, [analyzeCapture, captureFrame]);

  const startCycleTimer = useCallback(() => {
    clearCycleTimer();
    cycleTimerRef.current = window.setInterval(() => {
      void cycleTick();
    }, intervalSeconds * 1000);
  }, [clearCycleTimer, cycleTick, intervalSeconds]);

  const startCamera = useCallback(
    async (selectedDeviceId?: string) => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus("unsupported");
        setMessage(
          "Este navegador no permite el acceso a la cámara. Usa un navegador actualizado sobre HTTPS o localhost.",
        );
        return;
      }

      setStatus("requesting");
      setMessage("Solicitando permiso de cámara...");

      try {
        const constraints: MediaStreamConstraints = {
          audio: false,
          video: selectedDeviceId
            ? { deviceId: { exact: selectedDeviceId } }
            : { facingMode: "environment" },
        };
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        stopTracks();
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => undefined);
        }
        const available = await navigator.mediaDevices.enumerateDevices();
        const cameras = available.filter((device) => device.kind === "videoinput");
        setDevices(cameras);
        const activeTrack = stream.getVideoTracks()[0];
        setDeviceId(activeTrack?.getSettings().deviceId ?? "");
        setStatus("active");
        stoppedRef.current = false;
        pausedRef.current = false;
        setCycleStatus("waiting");
        setMessage(
          cameras.length > 1
            ? "Cámara activa. Las capturas automáticas ya están en marcha."
            : "Cámara activa. Las capturas automáticas ya están en marcha.",
        );
        startCycleTimer();
      } catch (error) {
        stopTracks();
        const name = error instanceof DOMException ? error.name : "";
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
          setStatus("denied");
          setMessage(
            "Permiso de cámara denegado. Habilita el acceso a la cámara en el navegador y vuelve a intentarlo.",
          );
        } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
          setStatus("unavailable");
          setMessage("No se encontró ninguna cámara disponible en este equipo.");
        } else if (name === "NotReadableError" || name === "TrackStartError") {
          setStatus("error");
          setMessage(
            "La cámara no pudo iniciarse porque ya está siendo usada por otra aplicación.",
          );
        } else {
          setStatus("error");
          setMessage(
            error instanceof Error
              ? `No se pudo activar la cámara: ${error.message}`
              : "No se pudo activar la cámara.",
          );
        }
      }
    },
    [startCycleTimer, stopTracks],
  );

  const pauseCycle = useCallback(() => {
    pausedRef.current = true;
    setCycleStatus("paused");
    setMessage("Análisis automáticos pausados. La cámara sigue mostrando vídeo.");
  }, []);

  const resumeCycle = useCallback(() => {
    pausedRef.current = false;
    setCycleStatus(busyRef.current ? "analyzing" : "waiting");
    setMessage("Análisis automáticos reanudados.");
  }, []);

  const stopCamera = useCallback(() => {
    stoppedRef.current = true;
    pausedRef.current = false;
    busyRef.current = false;
    clearCycleTimer();
    stopTracks();
    setStatus("idle");
    setCycleStatus("stopped");
    setMessage("Cámara detenida y pistas liberadas.");
  }, [clearCycleTimer, stopTracks]);

  const switchCamera = useCallback(
    async (nextDeviceId: string) => {
      setDeviceId(nextDeviceId);
      await startCamera(nextDeviceId);
    },
    [startCamera],
  );

  const changeInterval = useCallback(
    (seconds: number) => {
      setIntervalSeconds(seconds);
      if (!stoppedRef.current && cycleTimerRef.current !== null) {
        startCycleTimer();
      }
    },
    [startCycleTimer],
  );

  const captureManual = useCallback(async () => {
    const captured = await captureFrame();
    if (!captured) {
      setMessage("La cámara todavía no está entregando imagen. Repite la captura.");
      return;
    }
    setShot((current) => {
      if (current) {
        releaseUrl(current.url);
      }
      return captured;
    });
    setMessage("Fotografía capturada. Puedes analizarla o repetir la captura.");
  }, [captureFrame, releaseUrl]);

  const analyzeManual = useCallback(async () => {
    if (!shot) {
      return;
    }
    await onAnalyze(shot.file, "camera", shot.file.name);
  }, [onAnalyze, shot]);

  const cameraActive = status === "active";
  const busy = analysisStatus === "running";

  const cycleLabel = (() => {
    switch (cycleStatus) {
      case "analyzing":
        return "Analizando";
      case "waiting":
        return "Esperando siguiente captura";
      case "paused":
        return "Pausado";
      default:
        return "Detenido";
    }
  })();

  return (
    <div className="page">
      <PageHeader
        actions={
          <Badge dot tone={cameraActive ? "ready" : "neutral"}>
            {cameraActive ? cycleLabel : "Cámara desactivada"}
          </Badge>
        }
        description="Captura periódica de imágenes con la cámara del equipo, analizadas por el motor de clasificación."
        eyebrow="Módulo de captura"
        title="Cámara"
      />

      <div className="split-section split-section--wide">
        <section className="card card--flush">
          <div className="camera-viewport">
            <div className="camera-frame">
              <video className="camera-video" muted playsInline ref={videoRef} />
              {!cameraActive && (
                <div className="camera-overlay">
                  <span className="camera-placeholder-icon">
                    <Icon name="camera" size={34} />
                  </span>
                  <span className="camera-placeholder-text">
                    {status === "requesting"
                      ? "Solicitando acceso a la cámara..."
                      : "Sin cámara activa"}
                  </span>
                </div>
              )}
              {latest && cameraActive && (
                <span className="camera-shot-tag">
                  <Icon name="check" size={13} />
                  Última captura analizada
                </span>
              )}
              <span className="camera-corner camera-corner--tl" />
              <span className="camera-corner camera-corner--tr" />
              <span className="camera-corner camera-corner--bl" />
              <span className="camera-corner camera-corner--br" />
            </div>

            <div className="camera-toolbar">
              <span className="camera-indicator">
                <span
                  className={`status-dot ${
                    cameraActive ? "status-dot--ready" : "status-dot--pending"
                  }`}
                  aria-hidden="true"
                />
                {cameraActive ? cycleLabel : "Dispositivo detenido"}
              </span>
              <div className="camera-actions">
                {!cameraActive ? (
                  <button
                    className="button button--primary"
                    disabled={status === "requesting"}
                    onClick={() => void startCamera()}
                    type="button"
                  >
                    <Icon name="camera" size={16} />
                    {status === "requesting" ? "Solicitando..." : "Activar cámara"}
                  </button>
                ) : (
                  <>
                    {cycleStatus === "paused" ? (
                      <button className="button button--primary" onClick={resumeCycle} type="button">
                        <Icon name="arrow" size={16} />
                        Reanudar
                      </button>
                    ) : (
                      <button className="button button--secondary" onClick={pauseCycle} type="button">
                        <Icon name="clock" size={16} />
                        Pausar
                      </button>
                    )}
                    <button className="button button--secondary" onClick={stopCamera} type="button">
                      <Icon name="close" size={16} />
                      Detener
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="camera-meta-grid">
              <div className="camera-meta">
                <span className="camera-meta-label">Intervalo de captura</span>
                <select
                  aria-label="Intervalo entre capturas automáticas"
                  className="field-input field-input--compact"
                  onChange={(event) => changeInterval(Number(event.target.value))}
                  value={intervalSeconds}
                >
                  {INTERVAL_OPTIONS.map((seconds) => (
                    <option key={seconds} value={seconds}>
                      {seconds} segundos
                    </option>
                  ))}
                </select>
              </div>
              <div className="camera-meta">
                <span className="camera-meta-label">Última captura</span>
                <span className="camera-meta-value">{clockTime(lastCaptureAt)}</span>
              </div>
              <div className="camera-meta">
                <span className="camera-meta-label">Último análisis</span>
                <span className="camera-meta-value">{clockTime(lastAnalysisAt)}</span>
              </div>
            </div>

            {devices.length > 1 && (
              <label className="field field--inline">
                <span className="field-label">Cámara</span>
                <select
                  className="field-input"
                  onChange={(event) => void switchCamera(event.target.value)}
                  value={deviceId}
                >
                  {devices.map((device, index) => (
                    <option key={device.deviceId || index} value={device.deviceId}>
                      {device.label || `Cámara ${index + 1}`}
                    </option>
                  ))}
                </select>
              </label>
            )}

            {message && (
              <div
                className={`note ${
                  status === "error" || status === "denied" || status === "unavailable"
                    ? "note--error"
                    : "note--info"
                }`}
                role="status"
              >
                <Icon name="info" size={16} />
                <span>{message}</span>
              </div>
            )}

            {autoError && (
              <div className="note note--error" role="alert">
                <Icon name="info" size={16} />
                <span>Último análisis automático: {autoError}</span>
              </div>
            )}
          </div>
        </section>

        <section className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Último resultado</p>
              <h3>Clasificación en vivo</h3>
            </div>
            {latest && (
              <Badge dot tone="ready">
                {latest.result.className}
              </Badge>
            )}
          </div>

          {latest ? (
            <>
              <div className="preview-frame preview-frame--compact">
                <img alt="Última imagen analizada por la cámara" src={latest.url} />
              </div>
              <dl className="metric-list">
                <div>
                  <dt>Enfermedad detectada</dt>
                  <dd>{latest.result.className}</dd>
                </div>
                <div>
                  <dt>Confianza</dt>
                  <dd>{(latest.result.confidence * 100).toFixed(2)}%</dd>
                </div>
                <div>
                  <dt>Tiempo de trabajo</dt>
                  <dd>{latest.result.workMs.toFixed(2)} ms</dd>
                </div>
                <div>
                  <dt>Tiempo total</dt>
                  <dd>{latest.result.wallMs.toFixed(2)} ms</dd>
                </div>
              </dl>
              <h4 className="detail-subtitle">Probabilidades</h4>
              <ul className="probability-list">
                {latest.result.probabilities.map((probability) => (
                  <li key={probability.className}>
                    <span className="probability-label">{probability.className}</span>
                    <span className="probability-track">
                      <span
                        className={`probability-bar${
                          probability.className === latest.result.className ? " is-top" : ""
                        }`}
                        style={{ width: `${Math.max(probability.probability * 100, 0.4)}%` }}
                      />
                    </span>
                    <span className="probability-value">
                      {(probability.probability * 100).toFixed(2)}%
                    </span>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <div className="empty-state empty-state--compact">
              <span className="empty-state-icon">
                <Icon name="activity" size={22} />
              </span>
              <h3>Sin análisis automático todavía</h3>
              <p>
                Activa la cámara: cada {intervalSeconds} segundos se capturará una imagen y se
                enviará al motor de clasificación.
              </p>
            </div>
          )}

          <div className="card-heading card-heading--spaced">
            <div>
              <p className="eyebrow">Modalidad</p>
              <h3>Procesamiento</h3>
            </div>
          </div>
          <div className="modality-list" role="radiogroup" aria-label="Modalidad de procesamiento">
            {MODALITIES.map((option) => (
              <button
                aria-checked={modality === option.id}
                className={`modality-option${modality === option.id ? " is-selected" : ""}`}
                key={option.id}
                onClick={() => onModalityChange(option.id)}
                role="radio"
                type="button"
              >
                <span className="modality-radio" aria-hidden="true" />
                <span className="modality-option-copy">
                  <strong>{option.name}</strong>
                  <small>{option.description}</small>
                </span>
                <Badge>{option.unitLabel}</Badge>
              </button>
            ))}
          </div>

          {analysisError && (
            <div className="note note--error" role="alert">
              <Icon name="info" size={16} />
              <span>{analysisError}</span>
            </div>
          )}

          <div className="camera-capture-actions">
            <div className="camera-manual-grid">
              <button
                className="button button--secondary"
                disabled={!cameraActive}
                onClick={() => void captureManual()}
                type="button"
              >
                <Icon name="camera" size={16} />
                Capturar
              </button>
              <button
                className="button button--primary"
                disabled={!shot || busy}
                onClick={() => void analyzeManual()}
                type="button"
              >
                <Icon name="scan" size={16} />
                Analizar ahora
              </button>
            </div>
            {shot && (
              <p className="card-hint">
                Captura manual: {shot.file.name} ({(shot.file.size / 1024).toFixed(1)} KB)
              </p>
            )}
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Alcance del clasificador</p>
            <h3>Qué hace y qué no hace este módulo</h3>
          </div>
        </div>
        <div className="note note--info note--block">
          <Icon name="info" size={17} />
          <span>
            El modelo MobileNetV3 siempre asigna una de sus cinco clases. Si la cámara apunta a
            una pared, una persona u otro objeto, la clasificación mostrada no será correcta: este
            módulo clasifica imágenes, no detecta hojas de maíz.
          </span>
        </div>
        <div className="requirement-grid">
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="activity" size={18} />
            </span>
            <strong>Análisis periódico</strong>
            <small>
              Solo se envía una imagen por ciclo. Si el análisis anterior sigue en curso, esa
              captura se omite sin acumular solicitudes.
            </small>
          </div>
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="shield" size={18} />
            </span>
            <strong>Vídeo siempre fluido</strong>
            <small>
              La captura y el envío ocurren en segundo plano; la vista previa no se congela
              mientras el backend procesa.
            </small>
          </div>
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="cpu" size={18} />
            </span>
            <strong>Un análisis a la vez</strong>
            <small>
              El módulo nunca lanza dos peticiones simultáneas desde la cámara, para no competir
              con el clúster MPI.
            </small>
          </div>
        </div>
      </section>
    </div>
  );
}
