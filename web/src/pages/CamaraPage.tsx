import { useCallback, useEffect, useRef, useState } from "react";
import { blobToFile } from "../services/image";
import { translateClassName } from "../utils";
import type { AnalysisResponse } from "../types";
import { Badge } from "../components/Badge";
import { Icon } from "../components/Icon";
import { PageHeader } from "../components/PageHeader";

interface CamaraPageProps {
  onRunCameraAnalysis: (file: File, filename: string, signal?: AbortSignal) => Promise<AnalysisResponse>;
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

// Misma hoja si coincide la clase y la caja se solapa lo suficiente.
const SAME_TARGET_IOU = 0.45;
// Tolerancia antes de borrar un resultado cuando la hoja desaparece.
const LOST_LEAF_MS = 1500;
const LOST_LEAF_FRAMES = 3;
// Los rechazos por calidad (desenfoque, luz) toleran algo más.
const LOW_QUALITY_MS = 3000;

const boxIoU = (
  a: number[] | null | undefined,
  b: number[] | null | undefined,
): number => {
  if (!a || !b || a.length < 4 || b.length < 4) {
    return 0;
  }
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]);
  const y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a[2] * a[3] + b[2] * b[3] - intersection;
  return union > 0 ? intersection / union : 0;
};

export function CamaraPage({
  onRunCameraAnalysis,
}: CamaraPageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cycleTimerRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const session = useRef(0);
  const pausedRef = useRef(false);
  const stoppedRef = useRef(true);
  const lastUrlRef = useRef<string | null>(null);
  const latestRef = useRef<LatestAnalysis | null>(null);
  const missCountRef = useRef(0);
  const lastValidAtRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const stopCameraRef = useRef<() => void>(() => {});

  const [status, setStatus] = useState<CameraStatus>("idle");
  const [message, setMessage] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState<string>("");
  const [latest, setLatest] = useState<LatestAnalysis | null>(null);
  const [cycleStatus, setCycleStatus] = useState<CycleStatus>("stopped");

  const [lastCaptureAt, setLastCaptureAt] = useState<Date | null>(null);
  const [lastAnalysisAt, setLastAnalysisAt] = useState<Date | null>(null);
  const [autoError, setAutoError] = useState<string | null>(null);

  const REJECTION_REASONS: Record<string, string> = {
    blur: "Imagen borrosa. Enfoca mejor la hoja.",
    low_light: "Poca iluminación. Busca más luz.",
    overexposed: "Imagen sobreexpuesta. Evita la luz directa.",
    too_small: "Hoja muy pequeña. Acerca la cámara.",
    no_leaf: "No se detectó una hoja de maíz. Enfoca una hoja.",
    invalid_image: "Imagen no válida.",
    detector_no_leaf: "La imagen pasó el control de calidad, pero el detector no localizó una hoja con suficiente confianza.",
    not_maize: "Hoja localizada. El verificador no la reconoce como maíz.",
    context_uncertain: "Hoja localizada. La región y la imagen completa no coinciden en la verificación de maíz.",
    uncertain: "Resultado no concluyente. Acerque y enfoque mejor la hoja.",
    detector_unavailable: "El detector de hojas no está disponible.",
    validation_unavailable: "No se pudo verificar si la hoja es de maíz.",
  };
  const [capturedCount, setCapturedCount] = useState(0);
  const [rejectedCount, setRejectedCount] = useState(0);
  const [fps, setFps] = useState(0);
  const fpsWindowRef = useRef<number[]>([]);

  const stopTracks = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const clearCycleTimer = useCallback(() => {
    if (cycleTimerRef.current !== null) {
      window.clearTimeout(cycleTimerRef.current);
      cycleTimerRef.current = null;
    }
  }, []);

  // Tiempo minimo entre capturas: 2 FPS = 500 ms. El bucle se auto-planifica
  // segun el tiempo real de finalizacion de cada solicitud (sin acumular retraso).
  const MIN_FRAME_INTERVAL_MS = 500;

  useEffect(
    () => () => {
      ++session.current;
      stoppedRef.current = true;
      abortControllerRef.current?.abort();
      clearCycleTimer();
      stopTracks();
    },
    [clearCycleTimer, stopTracks],
  );

  // Libera la camara al cambiar de pestaña o cerrar la ventana (movil incluido).
  useEffect(() => {
    const handleVisibility = () => {
      if (document.visibilityState === "hidden" && streamRef.current) {
        stopCameraRef.current();
      }
    };
    const handleBeforeUnload = () => {
      stopCameraRef.current();
    };
    document.addEventListener("visibilitychange", handleVisibility);
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => {
      document.removeEventListener("visibilitychange", handleVisibility);
      window.removeEventListener("beforeunload", handleBeforeUnload);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (lastUrlRef.current) {
        URL.revokeObjectURL(lastUrlRef.current);
      }
    };
  }, []);

  // Resolucion de trabajo del pipeline. El modelo solo necesita 224x224; 640x480
  // es suficiente para el gate de calidad y reduce el payload ~10x frente a 1080p.
  const WORK_WIDTH = 640;
  const WORK_HEIGHT = 480;

  const captureFrame = useCallback(async (): Promise<CapturedShot | null> => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
      return null;
    }
    const canvas = document.createElement("canvas");
    canvas.width = WORK_WIDTH;
    canvas.height = WORK_HEIGHT;
    const context = canvas.getContext("2d");
    if (!context) {
      return null;
    }
    // Cubre el canvas manteniendo la relacion de aspecto del video.
    const scale = Math.max(WORK_WIDTH / video.videoWidth, WORK_HEIGHT / video.videoHeight);
    const drawWidth = video.videoWidth * scale;
    const drawHeight = video.videoHeight * scale;
    const offsetX = (WORK_WIDTH - drawWidth) / 2;
    const offsetY = (WORK_HEIGHT - drawHeight) / 2;
    context.drawImage(video, offsetX, offsetY, drawWidth, drawHeight);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.75),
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

  const clearLatest = useCallback(() => {
    releaseUrl(lastUrlRef.current);
    lastUrlRef.current = null;
    latestRef.current = null;
    setLatest(null);
  }, [releaseUrl]);

  const analyzeCapture = useCallback(
    async (captured: CapturedShot) => {
      busyRef.current = true;
      const generation = session.current;
      setCycleStatus("analyzing");
      try {
        const controller = new AbortController();
        abortControllerRef.current = controller;
        const result = await onRunCameraAnalysis(captured.file, captured.file.name, controller.signal);
        if (generation !== session.current || controller.signal.aborted) { releaseUrl(captured.url); return; }
        setLastAnalysisAt(new Date());
        const now = Date.now();
        fpsWindowRef.current = [...fpsWindowRef.current, now].slice(-6);
        if (fpsWindowRef.current.length >= 2) {
          const deltas: number[] = [];
          for (let i = 1; i < fpsWindowRef.current.length; i += 1) {
            deltas.push(fpsWindowRef.current[i] - fpsWindowRef.current[i - 1]);
          }
          const avg = deltas.reduce((a, b) => a + b, 0) / deltas.length;
          setFps(avg > 0 ? 1000 / avg : 0);
        }
        if (result.valid) {
          missCountRef.current = 0;
          lastValidAtRef.current = now;
          setCapturedCount((value) => value + 1);
          const shown = latestRef.current;
          const sameTarget =
            shown !== null &&
            shown.result.className === result.className &&
            boxIoU(shown.result.bbox, result.bbox) >= SAME_TARGET_IOU;
          if (sameTarget) {
            // Misma hoja: se conserva el resultado sin parpadeo.
            releaseUrl(captured.url);
          } else {
            const previousUrl = lastUrlRef.current;
            const next = { result, url: captured.url, finishedAt: new Date().toISOString() };
            lastUrlRef.current = captured.url;
            latestRef.current = next;
            setLatest(next);
            setAutoError(null);
            setMessage(
              `Diagnóstico: ${translateClassName(result.className)} (${(result.confidence * 100).toFixed(2)} %). El análisis en vivo continúa.`,
            );
            releaseUrl(previousUrl);
          }
        } else {
          missCountRef.current += 1;
          releaseUrl(captured.url);
          setRejectedCount((value) => value + 1);
          if (latestRef.current) {
            const msSinceValid = now - lastValidAtRef.current;
            const noLeaf = ["detector_no_leaf", "no_leaf", "not_maize", "too_small"].includes(result.reason);
            const limit = noLeaf ? LOST_LEAF_MS : LOW_QUALITY_MS;
            if (missCountRef.current >= LOST_LEAF_FRAMES || msSinceValid >= limit) {
              clearLatest();
              setMessage(null);
              setAutoError(
                REJECTION_REASONS[result.reason] ??
                  "Sin hoja enfocada. Enfoca una hoja de maíz para ver el diagnóstico.",
              );
            }
          }
        }
      } catch (error) {
        if (generation !== session.current) { releaseUrl(captured.url); return; }
        missCountRef.current += 1;
        releaseUrl(captured.url);
        setRejectedCount((value) => value + 1);
        if (latestRef.current && Date.now() - lastValidAtRef.current >= LOW_QUALITY_MS) {
          clearLatest();
        }
        setAutoError(
          error instanceof Error ? error.message : "No se pudo completar el análisis.",
        );
      } finally {
        if (generation === session.current) busyRef.current = false;
        if (generation === session.current && !stoppedRef.current) {
          setCycleStatus(pausedRef.current ? "paused" : "waiting");
        }
      }
    },
    [clearLatest, onRunCameraAnalysis, releaseUrl],
  );

  const cycleTickRef = useRef<() => Promise<void>>(async () => {});

  const scheduleNextTick = useCallback(() => {
    clearCycleTimer();
    cycleTimerRef.current = window.setTimeout(() => {
      void cycleTickRef.current();
    }, MIN_FRAME_INTERVAL_MS);
  }, [clearCycleTimer]);

  const cycleTick = useCallback(async () => {
    if (stoppedRef.current) {
      return;
    }
    if (pausedRef.current || busyRef.current) {
      scheduleNextTick();
      return;
    }
    const generation = session.current;
    const captured = await captureFrame();
    if (session.current !== generation) { releaseUrl(captured?.url ?? null); return; }
    if (!captured) {
      scheduleNextTick();
      return;
    }
    setLastCaptureAt(new Date());
    await analyzeCapture(captured);
    if (generation === session.current && !stoppedRef.current && !pausedRef.current) {
      scheduleNextTick();
    }
  }, [analyzeCapture, captureFrame, scheduleNextTick]);

  // Mantener el ref sincronizado para que scheduleNextTick pueda invocarlo.
  useEffect(() => {
    cycleTickRef.current = cycleTick;
  }, [cycleTick]);

  const startCycleTimer = useCallback(() => {
    clearCycleTimer();
    cycleTimerRef.current = window.setTimeout(() => {
      void cycleTick();
    }, 0);
  }, [clearCycleTimer, cycleTick]);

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
      const generation=++session.current;
      setMessage("Solicitando permiso de cámara...");

      try {
        const constraints: MediaStreamConstraints = {
          audio: false,
          video: selectedDeviceId
            ? {
                deviceId: { exact: selectedDeviceId },
                width: { ideal: 1280 },
                height: { ideal: 720 },
                frameRate: { ideal: 30, max: 30 },
              }
            : {
                facingMode: { ideal: "environment" },
                width: { ideal: 1280 },
                height: { ideal: 720 },
                frameRate: { ideal: 30, max: 30 },
              },
        };
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        if (session.current !== generation) { stream.getTracks().forEach(track => track.stop()); return; }
        stopTracks();
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => undefined);
        }
        const available = await navigator.mediaDevices.enumerateDevices();
        if (session.current !== generation) return;
        const cameras = available.filter((device) => device.kind === "videoinput");
        setDevices(cameras);
        const activeTrack = stream.getVideoTracks()[0];
        setDeviceId(activeTrack?.getSettings().deviceId ?? "");
        setStatus("active");
        stoppedRef.current = false;
        pausedRef.current = false;
        missCountRef.current = 0;
        lastValidAtRef.current = Date.now();
        setCycleStatus("waiting");
        setMessage("Cámara activa. Enfoca una hoja para analizarla en vivo.");
        startCycleTimer();
      } catch (error) {
        if (session.current !== generation) return;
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
    ++session.current;
    abortControllerRef.current?.abort(); busyRef.current = false;
    clearCycleTimer(); setAutoError(null);
    pausedRef.current = true;
    setCycleStatus("paused");
    setMessage("Análisis automáticos pausados. La cámara sigue mostrando vídeo.");
  }, [clearCycleTimer]);

  const resumeCycle = useCallback(() => {
    pausedRef.current = false;
    setCycleStatus(busyRef.current ? "analyzing" : "waiting");
    setMessage("Análisis automáticos reanudados.");
    scheduleNextTick();
  }, [scheduleNextTick]);

  const stopCamera = useCallback(() => {
    ++session.current; setLatest(null); setAutoError(null); setFps(0); fpsWindowRef.current=[];
    releaseUrl(lastUrlRef.current); lastUrlRef.current = null;
    latestRef.current = null; missCountRef.current = 0;
    stoppedRef.current = true;
    pausedRef.current = false;
    busyRef.current = false;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    clearCycleTimer();
    stopTracks();
    setStatus("idle");
    setCycleStatus("stopped");
    setMessage("Cámara detenida y pistas liberadas.");
  }, [clearCycleTimer, releaseUrl, stopTracks]);
  useEffect(() => {
    stopCameraRef.current = stopCamera;
  }, [stopCamera]);


  const switchCamera = useCallback(
    async (nextDeviceId: string) => {
      stopCamera(); setDeviceId(nextDeviceId);
      await startCamera(nextDeviceId);
    },
    [startCamera, stopCamera],
  );



  const cameraActive = status === "active";

  const cycleLabel = (() => {
    switch (cycleStatus) {
      case "analyzing":
      case "waiting":
        return "Cámara en vivo";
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
        description="Activa la cámara y enfoca una hoja. El análisis se actualiza automáticamente mientras el vídeo está en directo."
        eyebrow="Análisis en vivo"
        title="Cámara"
      />

      <div className="split-section split-section--wide">
        <section className="card card--flush">
          <div className="camera-viewport">
            <div className="camera-frame" style={{height: 'auto', aspectRatio: '4 / 3', overflow: 'hidden'}}>
              <video className="camera-video" muted playsInline ref={videoRef} />
              {latest?.result.bbox && <svg aria-label="Hoja detectada en el último fotograma" viewBox="0 0 640 480" style={{position:'absolute',inset:0,width:'100%',height:'100%',pointerEvents:'none'}}><rect x={latest.result.bbox[0]} y={latest.result.bbox[1]} width={latest.result.bbox[2]} height={latest.result.bbox[3]} fill="none" stroke="#5dff87" strokeWidth="3" /></svg>}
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
                  Fotograma analizado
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
                <span className="camera-meta-label">FPS procesados</span>
                <span className="camera-meta-value">{fps > 0 ? fps.toFixed(2) : "—"} fps</span>
              </div>
              <div className="camera-meta">
                <span className="camera-meta-label">Fotogramas válidos</span>
                <span className="camera-meta-value">{capturedCount}</span>
              </div>
              <div className="camera-meta">
                <span className="camera-meta-label">Rechazadas</span>
                <span className="camera-meta-value">{rejectedCount}</span>
              </div>
              <div className="camera-meta">
                <span className="camera-meta-label">Último fotograma</span>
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
                <span>{autoError}</span>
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
                  {translateClassName(latest.result.className)}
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
                      <dd>{translateClassName(latest.result.className)}</dd>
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
                    <span className="probability-label">{translateClassName(probability.className)}</span>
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
              <h3>{cameraActive ? 'Sin hoja enfocada' : 'Sin diagnóstico actual'}</h3>
              <p>
                {cameraActive
                  ? 'Enfoca una sola hoja de maíz. El resultado se mantiene mientras la hoja siga en el encuadre.'
                  : 'Activa la cámara y enfoca una hoja para analizarla en vivo.'}
              </p>
            </div>
          )}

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
            Enfoca una sola hoja de maíz. La clasificación automática compara cinco categorías entrenadas y no sustituye una evaluación agronómica.
          </span>
        </div>
        <div className="requirement-grid">
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="activity" size={18} />
            </span>
            <strong>Análisis periódico</strong>
            <small>
              La cámara envía un fotograma a la vez. El siguiente se analiza cuando termina la solicitud anterior.
            </small>
          </div>
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="shield" size={18} />
            </span>
            <strong>Vídeo siempre fluido</strong>
            <small>
              El análisis ocurre en segundo plano; la vista previa no se congela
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
