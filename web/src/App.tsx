import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { NAV_ITEMS, DEFAULT_SETTINGS, SETTINGS_STORAGE_KEY } from "./data/catalog";
import type {
  AnalysisRecord,
  AnalysisResponse,
  AnalysisSource,
  AppSettings,
  BackendHealth,
  ModalityId,
  SelectedImage,
  ToastMessage,
  ViewId,
} from "./types";
import { validateImageFile } from "./utils";
import { fetchBackendHealth, requestAnalysis } from "./services/api";
import { clearHistory, deleteRecord, listHistory, saveRecord } from "./services/history";
import { createThumbnail } from "./services/image";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { Icon } from "./components/Icon";
import { PanelPage } from "./pages/PanelPage";
import { AnalisisPage } from "./pages/AnalisisPage";
import { CamaraPage } from "./pages/CamaraPage";
import { ResultadosPage } from "./pages/ResultadosPage";
import { HistorialPage } from "./pages/HistorialPage";
import { ComparacionPage } from "./pages/ComparacionPage";
import { EstadisticasPage } from "./pages/EstadisticasPage";
import { ConfiguracionPage } from "./pages/ConfiguracionPage";

const VIEW_IDS = NAV_ITEMS.map((item) => item.id);

const readSettings = (): AppSettings => {
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) {
      return DEFAULT_SETTINGS;
    }
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return {
      apiBaseUrl: parsed.apiBaseUrl ?? DEFAULT_SETTINGS.apiBaseUrl,
      defaultModality: parsed.defaultModality ?? DEFAULT_SETTINGS.defaultModality,
      reducedMotion: parsed.reducedMotion ?? DEFAULT_SETTINGS.reducedMotion,
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
};

const viewFromHash = (): ViewId => {
  const candidate = window.location.hash.replace(/^#\/?/, "") as ViewId;
  return VIEW_IDS.includes(candidate) ? candidate : "inicio";
};

export default function App() {
  const [view, setView] = useState<ViewId>(viewFromHash);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [image, setImage] = useState<SelectedImage | null>(null);
  const [modality, setModality] = useState<ModalityId>(DEFAULT_SETTINGS.defaultModality);
  // Ref espejo de modality para que analyzeAndRecord lea siempre el valor vigente
  // sin re-crearse en cada cambio (evita stale closures en el bucle de camara).
  const modalityRef = useRef<ModalityId>(DEFAULT_SETTINGS.defaultModality);
  useEffect(() => {
    modalityRef.current = modality;
  }, [modality]);
  const [settings, setSettings] = useState<AppSettings>(readSettings);
  const [toast, setToast] = useState<ToastMessage | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [analysisStatus, setAnalysisStatus] = useState<"idle" | "running" | "error">("idle");
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthChecked, setHealthChecked] = useState(false);
  const [history, setHistory] = useState<AnalysisRecord[]>([]);
  const analysisRequest = useRef<AbortController | null>(null);

  useEffect(() => {
    const stored = readSettings();
    setSettings(stored);
    setModality(stored.defaultModality);
  }, []);

  useEffect(() => {
    const onHashChange = () => setView(viewFromHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("reduce-motion", settings.reducedMotion);
  }, [settings.reducedMotion]);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();

    const check = async () => {
      try {
        const result = await fetchBackendHealth(settings.apiBaseUrl, controller.signal);
        if (!cancelled) {
          setHealth(result);
          setHealthError(null);
        }
      } catch (error) {
        if (!cancelled) {
          setHealth(null);
          setHealthError(
            error instanceof Error ? error.message : "No se pudo contactar con el backend.",
          );
        }
      } finally {
        if (!cancelled) {
          setHealthChecked(true);
        }
      }
    };

    void check();
    const timer = window.setInterval(() => void check(), 30000);
    return () => {
      cancelled = true;
      controller.abort();
      window.clearInterval(timer);
    };
  }, [settings.apiBaseUrl]);

  useEffect(() => {
    if (!toast) {
      return;
    }
    const timer = window.setTimeout(() => setToast(null), 4200);
    return () => window.clearTimeout(timer);
  }, [toast]);

  useEffect(() => {
    return () => {
      if (image) {
        URL.revokeObjectURL(image.url);
      }
    };
  }, [image]);

  const navigate = useCallback((next: ViewId) => {
    setView(next);
    setSidebarOpen(false);
    window.location.hash = `/${next}`;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const notify = useCallback((message: string, tone: ToastMessage["tone"]) => {
    setToast({ id: Date.now(), message, tone });
  }, []);

  const selectImage = useCallback(
    (file: File) => {
      const problem = validateImageFile(file);
      if (problem) {
        notify(problem, "error");
        return;
      }
      setImage((current) => {
        if (current) {
          URL.revokeObjectURL(current.url);
        }
        return {
          file,
          url: URL.createObjectURL(file),
          name: file.name,
          size: file.size,
          type: file.type,
        };
      });
      notify("Imagen cargada. Lista para el envío al motor.", "success");
    },
    [notify],
  );

  const clearImage = useCallback(() => {
    setImage((current) => {
      if (current) {
        URL.revokeObjectURL(current.url);
      }
      return null;
    });
    setAnalysis(null);
    setAnalysisError(null);
    setAnalysisStatus("idle");
    notify("Imagen retirada del análisis.", "info");
  }, [notify]);
  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await listHistory());
    } catch {
      setHistory([]);
    }
  }, []);

  useEffect(() => {
    void refreshHistory();
  }, [refreshHistory]);

  const analyzeAndRecord = useCallback(
    async (
      file: File,
      source: AnalysisSource,
      filename: string,
      signal?: AbortSignal,
    ): Promise<AnalysisResponse> => {
      const result = await requestAnalysis(settings.apiBaseUrl, file, modalityRef.current, signal);
      setAnalysis(result);

      const thumbnail = await createThumbnail(file);
      const record: AnalysisRecord = {
        id: `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
        createdAt: new Date().toISOString(),
        source,
        filename,
        valid: result.valid,
        reason: result.reason,
        mode: result.mode,
        classId: result.classId,
        className: result.className,
        confidence: result.confidence,
        probabilities: result.probabilities,
        workMs: result.workMs,
        wallMs: result.wallMs,
        modelLoadMs: result.modelLoadMs,
        ranks: result.ranks,
        thumbnail,
      };
      try {
        await saveRecord(record);
        await refreshHistory();
      } catch {
        notify("El análisis se completó, pero no pudo guardarse en el historial.", "info");
      }
      return result;
    },
    [notify, refreshHistory, settings.apiBaseUrl],
  );

  const runAnalysis = useCallback(
    async (
      file: File,
      source: AnalysisSource,
      filename: string,
      options?: { navigate?: boolean },
    ) => {
      if (analysisStatus === "running") {
        return;
      }
      setAnalysisStatus("running");
      setAnalysisError(null);

      try {
        const result = await analyzeAndRecord(file, source, filename);
        notify(`Predicción recibida: ${result.className}.`, "success");
        if (options?.navigate !== false) {
          navigate("resultados");
        }
      } catch (error) {
        setAnalysisStatus("error");
        setAnalysisError(
          error instanceof Error ? error.message : "El análisis falló sin detalle.",
        );
      } finally {
        setAnalysisStatus("idle");
        analysisRequest.current = null;
      }
    },
    [analysisStatus, analyzeAndRecord, navigate, notify],
  );

  const runCameraAnalysis = useCallback(
    async (file: File, filename: string, signal?: AbortSignal): Promise<AnalysisResponse> => {
      if (analysisStatus === "running") {
        throw new Error("Ya hay un análisis en curso.");
      }
      setAnalysisStatus("running");
      setAnalysisError(null);
      try {
        const result = await analyzeAndRecord(file, "camera", filename, signal);
        return result;
      } catch (error) {
        setAnalysisStatus("error");
        setAnalysisError(
          error instanceof Error ? error.message : "El análisis falló sin detalle.",
        );
        throw error;
      } finally {
        setAnalysisStatus("idle");
      }
    },
    [analysisStatus, analyzeAndRecord],
  );

  const saveSettings = useCallback((next: AppSettings) => {
    setSettings(next);
    window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(next));
  }, []);

  const sectionLabel = useMemo(
    () => NAV_ITEMS.find((item) => item.id === view)?.label ?? "Panel principal",
    [view],
  );

  const page = (() => {
    switch (view) {
      case "inicio":
        return (
          <PanelPage
            health={health}
            healthChecked={healthChecked}
            healthError={healthError}
            onNavigate={navigate}
          />
        );
      case "analisis":
        return (
          <AnalisisPage
            analysisError={analysisError}
            analysisStatus={analysisStatus}
            image={image}
            modality={modality}
            onAnalyze={(file) => void runAnalysis(file, "file", file.name)}
            onClearImage={clearImage}
            onModalityChange={setModality}
            onOpenResults={() => navigate("resultados")}
            onSelectImage={selectImage}
          />
        );
      case "camara":
        return (
          <CamaraPage
            analysisError={analysisError}
            analysisStatus={analysisStatus}
            modality={modality}
            onAnalyze={(file, source, filename) => runAnalysis(file, source, filename, { navigate: false })}
            onModalityChange={setModality}
            onRunCameraAnalysis={(file, filename) => runCameraAnalysis(file, filename)}
          />
        );
      case "resultados":
        return (
          <ResultadosPage
            analysis={analysis}
            image={image}
            modality={modality}
            onGoToAnalysis={() => navigate("analisis")}
          />
        );
      case "historial":
        return (
          <HistorialPage
            history={history}
            onClear={async () => {
              await clearHistory();
              await refreshHistory();
              notify("Historial eliminado.", "info");
            }}
            onDelete={async (id) => {
              await deleteRecord(id);
              await refreshHistory();
              notify("Registro eliminado.", "info");
            }}
          />
        );
      case "procesamiento":
        return (
          <ComparacionPage
            apiBaseUrl={settings.apiBaseUrl}
            modality={modality}
            onModalityChange={setModality}
          />
        );
      case "estadisticas":
        return <EstadisticasPage history={history} />;
      case "configuracion":
        return (
          <ConfiguracionPage
            health={health}
            healthChecked={healthChecked}
            healthError={healthError}
            onModalityChange={setModality}
            onSave={saveSettings}
            settings={settings}
          />
        );
      default:
        return (
          <PanelPage
            health={health}
            healthChecked={healthChecked}
            healthError={healthError}
            onNavigate={navigate}
          />
        );
    }
  })();

  return (
    <div className="app-shell">
      <Sidebar
        currentView={view}
        health={health}
        onClose={() => setSidebarOpen(false)}
        onNavigate={navigate}
        open={sidebarOpen}
      />
      <div className="app-main">
        <Topbar onMenu={() => setSidebarOpen(true)} sectionLabel={sectionLabel} />
        <main className="app-content">{page}</main>
        <footer className="app-footer">
          <span>MaízVision · Fase 27 · Backend HTTP e integración real</span>
          <span className="footer-separator" aria-hidden="true" />
          <span>El motor C++ no se modifica desde esta interfaz</span>
        </footer>
      </div>

      {toast && (
        <div className={`toast toast--${toast.tone}`} role="status">
          <Icon name={toast.tone === "error" ? "info" : "check"} size={16} />
          <span>{toast.message}</span>
          <button
            aria-label="Cerrar aviso"
            className="toast-close"
            onClick={() => setToast(null)}
            type="button"
          >
            <Icon name="close" size={14} />
          </button>
        </div>
      )}
    </div>
  );
}
