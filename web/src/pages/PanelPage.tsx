import { CLASS_CATALOG, MODALITIES, MODULE_ITEMS } from "../data/catalog";
import type { BackendHealth, ViewId } from "../types";
import { Icon } from "../components/Icon";
import { Badge } from "../components/Badge";

interface PanelPageProps {
  onNavigate: (view: ViewId) => void;
  health: BackendHealth | null;
  healthChecked: boolean;
  healthError: string | null;
}

const SYSTEM_ROWS = [
  { label: "Núcleo C++ (4 modalidades)", state: "Disponible", tone: "ready" as const },
  { label: "Interfaz web", state: "En desarrollo", tone: "neutral" as const },
  { label: "Cámara en vivo", state: "Pendiente", tone: "pending" as const },
];

export function PanelPage({
  onNavigate,
  health,
  healthChecked,
  healthError,
}: PanelPageProps) {
  return (
    <div className="page">
      <section className="hero">
        <div className="hero-copy">
          <span className="hero-badge">
            <Icon name="leaf" size={15} />
            Fase 27 · Backend e integración real
          </span>
          <h1>Diagnóstico foliar para cada hoja de maíz.</h1>
          <p>
            MaízVision clasifica enfermedades en hojas de maíz con MobileNetV3-Small sobre ONNX
            Runtime, con cuatro modalidades de procesamiento paralelo y distribuido ya
            validadas en el clúster.
          </p>
          <div className="hero-actions">
            <button
              className="button button--primary"
              onClick={() => onNavigate("analisis")}
              type="button"
            >
              Analizar una imagen
              <Icon name="arrow" size={17} />
            </button>
            <button
              className="button button--secondary"
              onClick={() => onNavigate("procesamiento")}
              type="button"
            >
              Ver modalidades
            </button>
          </div>
          <ul className="hero-facts">
            <li>
              <Icon name="shield" size={15} />
              5 clases de enfermedad
            </li>
            <li>
              <Icon name="cpu" size={15} />
              224 × 224 px de entrada
            </li>
            <li>
              <Icon name="activity" size={15} />
              OpenCV + ONNX Runtime
            </li>
          </ul>
        </div>

        <div className="hero-panel" aria-hidden="true">
          <div className="hero-panel-top">
            <span>Estado del sistema</span>
            <span className="status-dot status-dot--ready" />
          </div>
          <div className="hero-visual">
            <span className="hero-ring hero-ring--outer" />
            <span className="hero-ring hero-ring--inner" />
            <span className="hero-leaf">
              <Icon name="leaf" size={42} />
            </span>
          </div>
          <div className="hero-panel-list">
            <span>Secuencial</span>
            <span>OpenMP</span>
            <span>MPI</span>
            <span>Híbrida</span>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Módulos</p>
            <h2>Acceso rápido</h2>
          </div>
          <p className="section-note">
            Cada módulo queda preparado para recibir datos reales del motor C++.
          </p>
        </div>
        <div className="module-grid">
          {MODULE_ITEMS.map((module) => (
            <button
              className="module-card"
              key={module.id}
              onClick={() => onNavigate(module.id)}
              type="button"
            >
              <span className="module-card-top">
                <span className="module-icon">
                  <Icon name={module.icon} size={19} />
                </span>
                <Badge dot tone={module.tone}>
                  {module.status}
                </Badge>
              </span>
              <span className="module-eyebrow">{module.eyebrow}</span>
              <strong className="module-title">{module.label}</strong>
              <span className="module-description">{module.description}</span>
              <span className="module-link">
                Abrir módulo
                <Icon name="arrow" size={15} />
              </span>
            </button>
          ))}
        </div>
      </section>

      <section className="split-section">
        <div className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Componentes</p>
              <h3>Estado del sistema</h3>
            </div>
          </div>
          <ul className="status-list">
            {SYSTEM_ROWS.map((row) => (
              <li key={row.label}>
                <span>{row.label}</span>
                <Badge dot tone={row.tone}>
                  {row.state}
                </Badge>
              </li>
            ))}
            <li>
              <span>Backend HTTP</span>
              <Badge dot tone={health ? "ready" : "pending"}>
                {health ? (health.status === "ok" ? "Operativo" : "Degradado") : "Sin contacto"}
              </Badge>
            </li>
          </ul>
          {healthError && (
            <div className="note note--pending" role="status">
              <Icon name="info" size={16} />
              <span>{healthError}</span>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Estado real del backend</p>
              <h3>Componentes verificados</h3>
            </div>
            {healthChecked && !health && <Badge>Sin conexión</Badge>}
          </div>
          {health ? (
            <ul className="status-list">
              <li>
                <span>Modelo ONNX</span>
                <Badge dot tone={health.model.available ? "ready" : "pending"}>
                  {health.model.available ? "Disponible" : "No encontrado"}
                </Badge>
              </li>
              <li>
                <span>Ejecutables de inferencia</span>
                <Badge dot tone={health.binaries.available ? "ready" : "pending"}>
                  {health.binaries.available ? "4 disponibles" : "Incompletos"}
                </Badge>
              </li>
              <li>
                <span>Entorno MPI</span>
                <Badge dot tone={health.mpi.available ? "ready" : "pending"}>
                  {health.mpi.available ? `${health.mpi.hosts.length} nodos` : "No disponible"}
                </Badge>
              </li>
              <li>
                <span>Servicio</span>
                <span className="status-value">
                  {health.service} {health.version}
                </span>
              </li>
            </ul>
          ) : (
            <div className="note note--info">
              <Icon name="info" size={16} />
              <span>
                {healthChecked
                  ? "El backend no responde en la URL configurada."
                  : "Consultando el estado del backend..."}
              </span>
            </div>
          )}
        </div>
      </section>

      <section className="split-section">
        <div className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Catálogo del modelo</p>
              <h3>Clases reconocidas</h3>
            </div>
          </div>
          <ul className="class-list">
            {CLASS_CATALOG.map((item) => (
              <li key={item.id}>
                <span className="class-index">{String(item.id).padStart(2, "0")}</span>
                <span className="class-copy">
                  <strong>{item.label}</strong>
                  <small>{item.modelName}</small>
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Modalidades</p>
              <h3>Formas de procesamiento disponibles</h3>
            </div>
            <button
              className="button button--ghost"
              onClick={() => onNavigate("procesamiento")}
              type="button"
            >
              Comparar
              <Icon name="arrow" size={16} />
            </button>
          </div>
          <div className="modality-strip">
            {MODALITIES.map((modality) => (
              <div className="modality-chip" key={modality.id}>
                <span className="modality-chip-index">{modality.accent}</span>
                <span className="modality-chip-copy">
                  <strong>{modality.name}</strong>
                  <small>{modality.description}</small>
                </span>
                <Badge>{modality.unitLabel}</Badge>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
