import { CLASS_CATALOG } from "../data/catalog";
import { translateClassName } from "../utils";
import type { AnalysisResponse, ModalityId, SelectedImage } from "../types";
import { Badge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { Icon } from "../components/Icon";
import { PageHeader } from "../components/PageHeader";

interface ResultadosPageProps {
  image: SelectedImage | null;
  analysis: AnalysisResponse | null;
  modality: ModalityId;
  onGoToAnalysis: () => void;
}

const MODALITY_LABEL: Record<ModalityId, string> = {
  sequential: "Secuencial",
  openmp: "OpenMP",
  mpi: "MPI",
  hybrid: "Híbrida MPI + OpenMP",
};

const percent = (value: number): string => `${(value * 100).toFixed(2)}%`;

export function ResultadosPage({ image, analysis, modality, onGoToAnalysis }: ResultadosPageProps) {
  return (
    <div className="page">
      <PageHeader
        actions={
          analysis ? (
            <Badge dot tone="ready">
              Predicción real
            </Badge>
          ) : (
            <Badge dot tone="pending">
              Pendiente de ejecución
            </Badge>
          )
        }
        description="Clase detectada, confianza y probabilidades devueltas por el modelo ONNX del clúster."
        eyebrow="Módulo de salida"
        title="Resultados"
      />

      {analysis ? (
        <div className="split-section split-section--wide">
          <section className="card">
            <div className="card-heading">
              <div>
                <p className="eyebrow">Imagen analizada</p>
                <h3>{analysis.filename || image?.name || "Imagen"}</h3>
              </div>
              <Badge>{MODALITY_LABEL[analysis.mode]}</Badge>
            </div>
            {image && (
              <div className="preview-frame preview-frame--large">
                <img alt="Hoja analizada por el motor" src={image.url} />
              </div>
            )}
          </section>

          <section className="card">
            <div className="card-heading">
              <div>
                <p className="eyebrow">Predicción</p>
                <h3>Diagnóstico</h3>
              </div>
            </div>

            <div className="result-placeholder result-placeholder--filled">
              <span className="result-placeholder-label">Enfermedad detectada</span>
              <span className="result-placeholder-value">{translateClassName(analysis.className)}</span>
              <span className="result-placeholder-note">
                Clase {analysis.classId} del modelo MobileNetV3-Small.
              </span>
            </div>

            <dl className="metric-list">
              <div>
                <dt>Confianza</dt>
                <dd>{percent(analysis.confidence)}</dd>
              </div>
              <div>
                <dt>Modalidad</dt>
                <dd>{MODALITY_LABEL[analysis.mode]}</dd>
              </div>
              <div>
                <dt>Tiempo de trabajo</dt>
                <dd>{analysis.workMs.toFixed(2)} ms</dd>
              </div>
              <div>
                <dt>Tiempo total</dt>
                <dd>{analysis.wallMs.toFixed(2)} ms</dd>
              </div>
              <div>
                <dt>Carga del modelo</dt>
                <dd>{analysis.modelLoadMs.toFixed(2)} ms</dd>
              </div>
              <div>
                <dt>Rangos MPI</dt>
                <dd>{analysis.ranks > 0 ? analysis.ranks : "—"}</dd>
              </div>
            </dl>
          </section>
        </div>
      ) : (
        <section className="card">
          <EmptyState
            action={
              <button className="button button--primary" onClick={onGoToAnalysis} type="button">
                Ir al análisis
                <Icon name="arrow" size={16} />
              </button>
            }
            description="Ejecuta un análisis en el módulo de entrada para obtener la predicción real del modelo."
            icon="results"
            title="Todavía no hay una predicción"
          />
          <div className="note note--info">
            <Icon name="info" size={16} />
            <span>
              Modalidad seleccionada para el próximo análisis: {MODALITY_LABEL[modality]}.
            </span>
          </div>
        </section>
      )}

      {analysis && (
        <section className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Probabilidades</p>
              <h3>Distribución por clase</h3>
            </div>
            <Badge>Respuesta del backend</Badge>
          </div>
          <ul className="probability-list">
            {analysis.probabilities.map((probability) => (
              <li key={probability.className}>
                <span className="probability-label">{translateClassName(probability.className)}</span>
                <span className="probability-track">
                  <span
                    className={`probability-bar${
                      probability.className === analysis.className ? " is-top" : ""
                    }`}
                    style={{ width: `${Math.max(probability.probability * 100, 0.4)}%` }}
                  />
                </span>
                <span className="probability-value">{percent(probability.probability)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Salida del modelo</p>
            <h3>Clases que puede devolver MobileNetV3-Small</h3>
          </div>
        </div>
        <div className="class-grid">
          {CLASS_CATALOG.map((item) => (
            <div
              className={`class-card${
                analysis && analysis.classId === item.id ? " is-active" : ""
              }`}
              key={item.id}
            >
              <span className="class-index">{String(item.id).padStart(2, "0")}</span>
              <span className="class-copy">
                <strong>{item.label}</strong>
                <small>{item.modelName}</small>
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
