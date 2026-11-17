import { useMemo, useState } from "react";
import { CLASS_CATALOG, MODALITIES } from "../data/catalog";
import type { AnalysisRecord, ModalityId } from "../types";
import { Badge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { Icon } from "../components/Icon";
import { translateClassName } from "../utils";
import { PageHeader } from "../components/PageHeader";
import { ThumbnailImage } from "../components/ThumbnailImage";

interface HistorialPageProps {
  history: AnalysisRecord[];
  onDelete: (id: string) => void;
  onClear: () => void;
}

const formatDateTime = (iso: string): string => {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return new Intl.DateTimeFormat("es-ES", {
    dateStyle: "short",
    timeStyle: "medium",
  }).format(date);
};

const formatDuration = (milliseconds: number): string => `${milliseconds.toFixed(2)} ms`;

const sourceLabel = (record: AnalysisRecord): string =>
  record.source === "camera" ? "Cámara" : "Archivo";

export function HistorialPage({ history, onDelete, onClear }: HistorialPageProps) {
  const [modalityFilter, setModalityFilter] = useState<ModalityId | "all">("all");
  const [classFilter, setClassFilter] = useState<number | "all">("all");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [confirmingClear, setConfirmingClear] = useState(false);

  const classes = useMemo(() => {
    const unique = new Map<number, string>();
    history.forEach((record) => unique.set(record.classId, record.className));
    return [...unique.entries()];
  }, [history]);

  const filtered = useMemo(
    () =>
      history.filter(
        (record) =>
          (modalityFilter === "all" || record.mode === modalityFilter) &&
          (classFilter === "all" || record.classId === classFilter),
      ),
    [classFilter, history, modalityFilter],
  );

  return (
    <div className="page">
      <PageHeader
        actions={
          history.length > 0 ? (
            <Badge dot tone="neutral">
              {history.length} análisis registrados
            </Badge>
          ) : (
            <Badge dot tone="pending">
              Sin registros
            </Badge>
          )
        }
        description="Análisis completados desde esta interfaz, guardados localmente en el navegador."
        eyebrow="Módulo de registro"
        title="Historial"
      />

      <section className="card card--flush">
        <div className="table-toolbar">
          <div className="table-toolbar-left">
            <span className="table-caption">Análisis de la sesión</span>
          </div>
          <div className="table-toolbar-right">
            <select
              aria-label="Filtrar por modalidad"
              className="field-input field-input--compact"
              onChange={(event) =>
                setModalityFilter(event.target.value as ModalityId | "all")
              }
              value={modalityFilter}
            >
              <option value="all">Todas las modalidades</option>
              {MODALITIES.map((modality) => (
                <option key={modality.id} value={modality.id}>
                  {modality.name}
                </option>
              ))}
            </select>
            <select
              aria-label="Filtrar por clase"
              className="field-input field-input--compact"
              onChange={(event) =>
                setClassFilter(event.target.value === "all" ? "all" : Number(event.target.value))
              }
              value={classFilter}
            >
              <option value="all">Todas las clases</option>
              {classes.map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
            </select>
            {history.length > 0 && (
              <button
                className="button button--ghost"
                onClick={() => setConfirmingClear(true)}
                type="button"
              >
                <Icon name="close" size={15} />
                Limpiar
              </button>
            )}
          </div>
        </div>

        {confirmingClear && (
          <div className="confirm-bar">
            <span>
              ¿Eliminar los {history.length} registros del historial? Esta acción no se puede
              deshacer.
            </span>
            <div className="confirm-actions">
              <button
                className="button button--ghost"
                onClick={() => setConfirmingClear(false)}
                type="button"
              >
                Cancelar
              </button>
              <button
                className="button button--danger"
                onClick={() => {
                  setConfirmingClear(false);
                  onClear();
                }}
                type="button"
              >
                Eliminar todo
              </button>
            </div>
          </div>
        )}

        {filtered.length === 0 ? (
          <div className="table-scroll">
            <EmptyState
              description={
                history.length === 0
                  ? "Los análisis completados con un archivo o con la cámara se guardarán aquí automáticamente."
                  : "Ningún registro coincide con los filtros seleccionados."
              }
              icon="history"
              title={history.length === 0 ? "Sin registros por ahora" : "Sin coincidencias"}
            />
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Fecha</th>
                  <th scope="col">Imagen</th>
                  <th scope="col">Origen</th>
                  <th scope="col">Modalidad</th>
                  <th scope="col">Resultado</th>
                  <th scope="col">Confianza</th>
                  <th scope="col">Tiempo</th>
                  <th scope="col" />
                </tr>
              </thead>
              <tbody>
                {filtered.map((record) => {
                  const expanded = expandedId === record.id;
                  return (
                    <tr className={expanded ? "is-expanded" : undefined} key={record.id}>
                      <td>{formatDateTime(record.createdAt)}</td>
                      <td className="cell-file">{record.filename}</td>
                      <td>
                        <Badge>{sourceLabel(record)}</Badge>
                      </td>
                      <td>
                        {MODALITIES.find((item) => item.id === record.mode)?.name ?? record.mode}
                      </td>
                      <td>
                        <strong className="cell-class">{translateClassName(record.className)}</strong>
                      </td>
                      <td>{(record.confidence * 100).toFixed(2)}%</td>
                      <td>{formatDuration(record.workMs)}</td>
                      <td>
                        <div className="row-actions">
                          <button
                            aria-expanded={expanded}
                            className="icon-button"
                            onClick={() => setExpandedId(expanded ? null : record.id)}
                            title={expanded ? "Ocultar detalle" : "Ver detalle"}
                            type="button"
                          >
                            <Icon name="chevron" size={16} />
                          </button>
                          <button
                            aria-label="Eliminar registro"
                            className="icon-button icon-button--danger"
                            onClick={() => onDelete(record.id)}
                            title="Eliminar registro"
                            type="button"
                          >
                            <Icon name="close" size={15} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {expandedId && (
        <section className="card">
          {(() => {
            const record = filtered.find((item) => item.id === expandedId);
            if (!record) {
              return null;
            }
            return (
              <>
                <div className="card-heading">
                  <div>
                    <p className="eyebrow">Detalle del análisis</p>
                    <h3>{record.filename}</h3>
                  </div>
                  <Badge>{sourceLabel(record)}</Badge>
                </div>

                <div className="detail-grid">
                  {record.thumbnail && (
                    <div className="detail-thumbnail">
                      <ThumbnailImage
                        alt="Imagen analizada registrada"
                        blob={record.thumbnail}
                      />
                    </div>
                  )}
                  <div className="detail-body">
                    <dl className="metric-list">
                      <div>
                        <dt>Clase predicha</dt>
                        <dd>
                          {record.className} (id {record.classId})
                        </dd>
                      </div>
                      <div>
                        <dt>Confianza</dt>
                        <dd>{(record.confidence * 100).toFixed(2)}%</dd>
                      </div>
                      <div>
                        <dt>Modalidad</dt>
                        <dd>
                          {MODALITIES.find((item) => item.id === record.mode)?.name ?? record.mode}
                        </dd>
                      </div>
                      <div>
                        <dt>Rangos MPI</dt>
                        <dd>{record.ranks > 0 ? record.ranks : "—"}</dd>
                      </div>
                      <div>
                        <dt>Tiempo de trabajo</dt>
                        <dd>{formatDuration(record.workMs)}</dd>
                      </div>
                      <div>
                        <dt>Tiempo total</dt>
                        <dd>{formatDuration(record.wallMs)}</dd>
                      </div>
                      <div>
                        <dt>Carga del modelo</dt>
                        <dd>{formatDuration(record.modelLoadMs)}</dd>
                      </div>
                      <div>
                        <dt>Fecha y hora</dt>
                        <dd>{formatDateTime(record.createdAt)}</dd>
                      </div>
                    </dl>

                    <h4 className="detail-subtitle">Probabilidades</h4>
                    <ul className="probability-list">
                      {record.probabilities.map((probability) => (
                        <li key={probability.className}>
                          <span className="probability-label">{probability.className}</span>
                          <span className="probability-track">
                            <span
                              className={`probability-bar${
                                probability.className === record.className ? " is-top" : ""
                              }`}
                              style={{
                                width: `${Math.max(probability.probability * 100, 0.4)}%`,
                              }}
                            />
                          </span>
                          <span className="probability-value">
                            {(probability.probability * 100).toFixed(2)}%
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </>
            );
          })()}
        </section>
      )}

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Almacenamiento</p>
            <h3>Dónde viven estos datos</h3>
          </div>
        </div>
        <div className="requirement-grid">
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="shield" size={18} />
            </span>
            <strong>Solo en este navegador</strong>
            <small>
              Los registros se guardan en IndexedDB del navegador. No se envían a ningún servidor
              adicional.
            </small>
          </div>
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="image" size={18} />
            </span>
            <strong>Miniaturas reducidas</strong>
            <small>
              Se conserva una miniatura de 320 px para identificar el análisis sin ocupar espacio
              innecesario.
            </small>
          </div>
          <div className="requirement">
            <span className="requirement-icon">
              <Icon name="info" size={18} />
            </span>
            <strong>Solo análisis exitosos</strong>
            <small>
              Las peticiones fallidas no se registran en el historial.
            </small>
          </div>
        </div>
        <p className="card-hint card-hint--left">
          Clases del modelo: {CLASS_CATALOG.map((item) => item.label).join(", ")}.
        </p>
      </section>
    </div>
  );
}
