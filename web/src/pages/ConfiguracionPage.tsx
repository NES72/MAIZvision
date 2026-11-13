import { useState } from "react";
import { MODALITIES } from "../data/catalog";
import { checkApiHealth } from "../services/api";
import type { AppSettings, BackendHealth, ModalityId } from "../types";
import { Badge } from "../components/Badge";
import { Icon } from "../components/Icon";
import { PageHeader } from "../components/PageHeader";

interface ConfiguracionPageProps {
  settings: AppSettings;
  onSave: (settings: AppSettings) => void;
  onModalityChange: (modality: ModalityId) => void;
  health: BackendHealth | null;
  healthChecked: boolean;
  healthError: string | null;
}
type ConnectionState =
  | { status: "idle"; message: string }
  | { status: "testing"; message: string }
  | { status: "ok"; message: string }
  | { status: "error"; message: string };

export function ConfiguracionPage({
  settings,
  onSave,
  onModalityChange,
  health,
  healthError,
}: ConfiguracionPageProps) {
  const [apiBaseUrl, setApiBaseUrl] = useState(settings.apiBaseUrl);
  const [defaultModality, setDefaultModality] = useState<ModalityId>(
    settings.defaultModality,
  );
  const [reducedMotion, setReducedMotion] = useState(settings.reducedMotion);
  const [connection, setConnection] = useState<ConnectionState>({
    status: "idle",
    message: "Sin comprobaciones realizadas.",
  });
  const [savedAt, setSavedAt] = useState<string | null>(null);

  const testConnection = async () => {
    setConnection({ status: "testing", message: "Comprobando la respuesta del backend..." });
    const result = await checkApiHealth(apiBaseUrl);
    setConnection({
      status: result.ok ? "ok" : "error",
      message: result.message,
    });
  };

  const handleSave = () => {
    onSave({ apiBaseUrl, defaultModality, reducedMotion });
    onModalityChange(defaultModality);
    setSavedAt(
      new Intl.DateTimeFormat("es-ES", { hour: "2-digit", minute: "2-digit" }).format(
        new Date(),
      ),
    );
  };

  return (
    <div className="page">
      <PageHeader
        actions={
          savedAt ? (
            <Badge dot tone="ready">
              Guardado a las {savedAt}
            </Badge>
          ) : (
            <Badge>Preferencias locales</Badge>
          )
        }
        description="Ajusta la conexión prevista con el backend y las preferencias de la interfaz."
        eyebrow="Preferencias"
        title="Configuración"
      />

      <div className="split-section split-section--wide">
        <section className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Conexión</p>
              <h3>Backend HTTP</h3>
            </div>
            <Badge dot tone={health ? (health.status === "ok" ? "ready" : "pending") : "pending"}>
              {health ? (health.status === "ok" ? "Operativo" : "Degradado") : "Sin contacto"}
            </Badge>
          </div>

          <label className="field">
            <span className="field-label">URL base de la API</span>
            <input
              className="field-input"
              onChange={(event) => setApiBaseUrl(event.target.value)}
              placeholder="http://localhost:8000/api"
              spellCheck={false}
              type="url"
              value={apiBaseUrl}
            />
            <span className="field-hint">
              El servicio de inferencia HTTP se ejecuta dentro del contenedor master. Ajusta la
              dirección si publicas el puerto en otro host.
            </span>
          </label>

          <button
            className="button button--secondary"
            disabled={connection.status === "testing"}
            onClick={() => void testConnection()}
            type="button"
          >
            <Icon name="activity" size={16} />
            {connection.status === "testing" ? "Comprobando..." : "Probar conexión"}
          </button>

          <div
            className={`connection-result connection-result--${connection.status}`}
            role="status"
          >
            <Icon
              name={connection.status === "ok" ? "check" : "info"}
              size={16}
            />
            <span>{connection.message}</span>
          </div>

          {healthError && (
            <div className="note note--pending">
              <Icon name="info" size={16} />
              <span>
                Última consulta automática: {healthError} Publica el puerto del backend o
                ajusta la URL para conectar desde este equipo.
              </span>
            </div>
          )}

          {health && (
            <dl className="metric-list metric-list--wide">
              <div>
                <dt>Servicio</dt>
                <dd>
                  {health.service} {health.version}
                </dd>
              </div>
              <div>
                <dt>Modelo</dt>
                <dd>{health.model.available ? "Disponible" : "No encontrado"}</dd>
              </div>
              <div>
                <dt>Nodos MPI</dt>
                <dd>{health.mpi.hosts.join(", ")}</dd>
              </div>
              <div>
                <dt>Última consulta</dt>
                <dd>{health.timestampUtc}</dd>
              </div>
            </dl>
          )}
        </section>

        <section className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Procesamiento</p>
              <h3>Modalidad por defecto</h3>
            </div>
          </div>

          <label className="field">
            <span className="field-label">Modalidad seleccionada al iniciar</span>
            <select
              className="field-input"
              onChange={(event) => {
                const value = event.target.value as ModalityId;
                setDefaultModality(value);
                onModalityChange(value);
              }}
              value={defaultModality}
            >
              {MODALITIES.map((modality) => (
                <option key={modality.id} value={modality.id}>
                  {modality.name} · {modality.unitLabel}
                </option>
              ))}
            </select>
            <span className="field-hint">
              Se aplica a los módulos de análisis y comparación de la interfaz.
            </span>
          </label>

          <label className="switch-row">
            <span>
              <strong>Reducir el movimiento</strong>
              <small>Desactiva las transiciones y animaciones de la interfaz.</small>
            </span>
            <input
              checked={reducedMotion}
              className="switch-input"
              onChange={(event) => setReducedMotion(event.target.checked)}
              type="checkbox"
            />
            <span className="switch-control" aria-hidden="true" />
          </label>

          <div className="note note--info">
            <Icon name="info" size={16} />
            <span>
              Las preferencias se guardan en el navegador (localStorage). No modifican el
              núcleo C++ ni los contenedores.
            </span>
          </div>

          <div className="card-actions">
            <button className="button button--primary button--full" onClick={handleSave} type="button">
              <Icon name="check" size={16} />
              Guardar preferencias
            </button>
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Entorno</p>
            <h3>Información del sistema mostrado</h3>
          </div>
        </div>
        <dl className="metric-list metric-list--wide">
          <div>
            <dt>Motor de inferencia</dt>
            <dd>ONNX Runtime 1.31.1 · MobileNetV3-Small</dd>
          </div>
          <div>
            <dt>Procesamiento de imagen</dt>
            <dd>OpenCV 4.6.0 · 224 × 224 RGB</dd>
          </div>
          <div>
            <dt>Paralelismo</dt>
            <dd>OpenMP 4.5 · Open MPI 4.1.6</dd>
          </div>
          <div>
            <dt>Entorno oficial</dt>
            <dd>Ubuntu 24.04 en Docker Compose</dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
