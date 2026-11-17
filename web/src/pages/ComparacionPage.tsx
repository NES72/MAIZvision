import { useMemo, useRef, useState } from "react";
import { MODALITIES } from "../data/catalog";
import { requestAnalysis } from "../services/api";
import { validateImageFile, translateClassName } from "../utils";
import type { ComparisonRow, ModalityId } from "../types";
import { Badge } from "../components/Badge";
import { Icon } from "../components/Icon";
import { PageHeader } from "../components/PageHeader";

interface ComparacionPageProps {
  apiBaseUrl: string;
  modality: ModalityId;
  onModalityChange: (modality: ModalityId) => void;
}

interface ComparisonImage {
  file: File;
  preview: string;
}

const MODE_ORDER: ModalityId[] = ["sequential", "openmp", "mpi", "hybrid"];

export function ComparacionPage({
  apiBaseUrl,
  modality,
  onModalityChange,
}: ComparacionPageProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [image, setImage] = useState<ComparisonImage | null>(null);
  const [rows, setRows] = useState<ComparisonRow[]>([]);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const selectFile = (file: File) => {
    const problem = validateImageFile(file);
    if (problem) {
      setError(problem);
      return;
    }
    setError(null);
    setImage({ file, preview: URL.createObjectURL(file) });
    setRows([]);
  };

  const runComparison = async () => {
    if (!image || running) {
      return;
    }
    setRunning(true);
    setError(null);
    setRows([]);
    const results: ComparisonRow[] = [];

    for (const mode of MODE_ORDER) {
      setProgress(`Ejecutando ${MODALITIES.find((item) => item.id === mode)?.name}...`);
      try {
        const response = await requestAnalysis(apiBaseUrl, image.file, mode);
        results.push({
          mode,
          status: "ok",
          classId: response.classId,
          className: response.className,
          confidence: response.confidence,
          workMs: response.workMs,
          wallMs: response.wallMs,
          modelLoadMs: response.modelLoadMs,
          ranks: response.ranks,
        });
      } catch (requestError) {
        results.push({
          mode,
          status: "error",
          error:
            requestError instanceof Error ? requestError.message : "Error en la ejecución.",
        });
      }
      setRows([...results]);
    }

    setProgress(null);
    setRunning(false);
  };

  const summary = useMemo(() => {
    const successful = rows.filter((row) => row.status === "ok");
    const failed = rows.filter((row) => row.status === "error");
    const classes = new Set(successful.map((row) => row.className));
    const complete = rows.length === MODE_ORDER.length && failed.length === 0;
    const agree = complete && classes.size === 1;
    const maxWork = Math.max(
      0,
      ...successful.map((row) => row.workMs ?? 0),
    );
    return { successful, failed, agree, complete, maxWork };
  }, [rows]);

  return (
    <div className="page">
      <PageHeader
        actions={
          <Badge dot tone={rows.length > 0 ? "ready" : "neutral"}>
            {rows.length > 0 ? "Comparación ejecutada" : "Sin ejecuciones"}
          </Badge>
        }
        description="Envía la misma imagen a las cuatro modalidades y contrasta los resultados reales."
        eyebrow="Módulo de rendimiento"
        title="Comparación de procesamiento"
      />

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Paso 1</p>
            <h3>Imagen de la comparación</h3>
          </div>
          {image && (
            <button
              className="button button--ghost"
              onClick={() => {
                setImage(null);
                setRows([]);
              }}
              type="button"
            >
              <Icon name="close" size={15} />
              Quitar
            </button>
          )}
        </div>

        {image ? (
          <div className="comparison-source">
            <div className="preview-frame preview-frame--compact">
              <img alt="Imagen seleccionada para la comparación" src={image.preview} />
            </div>
            <div className="comparison-source-copy">
              <dl className="file-meta">
                <div>
                  <dt>Archivo</dt>
                  <dd>{image.file.name}</dd>
                </div>
                <div>
                  <dt>Tamaño</dt>
                  <dd>{(image.file.size / 1024).toFixed(1)} KB</dd>
                </div>
              </dl>
              <button
                className="button button--secondary"
                onClick={() => inputRef.current?.click()}
                type="button"
              >
                <Icon name="upload" size={16} />
                Cambiar imagen
              </button>
            </div>
          </div>
        ) : (
          <button
            className="dropzone"
            onClick={() => inputRef.current?.click()}
            type="button"
          >
            <span className="dropzone-icon">
              <Icon name="upload" size={22} />
            </span>
            <strong>Selecciona una imagen para comparar</strong>
            <span>La misma imagen se enviará a las cuatro modalidades</span>
          </button>
        )}

        <input
          accept="image/jpeg,image/png,image/webp"
          className="visually-hidden"
          onChange={(event) => {
            const file = event.target.files?.item(0);
            if (file) {
              selectFile(file);
            }
            event.target.value = "";
          }}
          ref={inputRef}
          type="file"
        />

        {error && (
          <div className="note note--error" role="alert">
            <Icon name="info" size={16} />
            <span>{error}</span>
          </div>
        )}

        <div className="card-actions">
          <button
            className="button button--primary button--full"
            disabled={!image || running}
            onClick={() => void runComparison()}
            type="button"
          >
            {running ? (
              <>
                <span className="spinner" aria-hidden="true" />
                {progress ?? "Comparando..."}
              </>
            ) : (
              <>
                <Icon name="layers" size={17} />
                Ejecutar las cuatro modalidades
              </>
            )}
          </button>
          <p className="card-hint">
            Las ejecuciones son secuenciales para no interferir con el clúster MPI.
          </p>
        </div>
      </section>

      {rows.length > 0 && (
        <section className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Paso 2</p>
              <h3>Resultados por modalidad</h3>
            </div>
            {summary.agree ? (
              <Badge dot tone="ready">
                Las cuatro coinciden
              </Badge>
            ) : summary.complete ? (
              <Badge dot tone="pending">
                Las modalidades difieren
              </Badge>
            ) : (
              <Badge dot tone="pending">
                Comparación incompleta
              </Badge>
            )}
          </div>

          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Modalidad</th>
                  <th scope="col">Clase predicha</th>
                  <th scope="col">Confianza</th>
                  <th scope="col">Tiempo de trabajo</th>
                  <th scope="col">Tiempo total</th>
                  <th scope="col">Carga del modelo</th>
                  <th scope="col">Rangos MPI</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.mode}>
                    <td>
                      {MODALITIES.find((item) => item.id === row.mode)?.name ?? row.mode}
                    </td>
                    {row.status === "ok" ? (
                      <>
                        <td>
                          <strong className="cell-class">{translateClassName(row.className ?? "")}</strong>
                        </td>
                        <td>{((row.confidence ?? 0) * 100).toFixed(2)}%</td>
                        <td>{(row.workMs ?? 0).toFixed(2)} ms</td>
                        <td>{(row.wallMs ?? 0).toFixed(2)} ms</td>
                        <td>{(row.modelLoadMs ?? 0).toFixed(2)} ms</td>
                        <td>{(row.ranks ?? 0) > 0 ? row.ranks : "—"}</td>
                      </>
                    ) : (
                      <td colSpan={6} className="cell-error">
                        {row.error}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {summary.successful.length > 0 && (
            <div className="comparison-chart">
              <p className="eyebrow">Tiempo de trabajo por modalidad</p>
              {summary.successful.map((row) => (
                <div className="comparison-bar-row" key={row.mode}>
                  <span className="comparison-bar-label">
                    {MODALITIES.find((item) => item.id === row.mode)?.name ?? row.mode}
                  </span>
                  <span className="comparison-bar-track">
                    <span
                      className="comparison-bar"
                      style={{
                        width: `${
                          summary.maxWork > 0
                            ? Math.max(((row.workMs ?? 0) / summary.maxWork) * 100, 2)
                            : 0
                        }%`,
                      }}
                    />
                  </span>
                  <span className="comparison-bar-value">{(row.workMs ?? 0).toFixed(2)} ms</span>
                </div>
              ))}
            </div>
          )}

          <div className="note note--info">
            <Icon name="info" size={16} />
            <span>
              {summary.complete
                ? summary.agree
                  ? "Las cuatro modalidades devolvieron la misma clase para esta imagen, lo que confirma que la paralelización no altera la predicción. El menor tiempo de trabajo indica la modalidad más rápida en esta ejecución, pero con una sola imagen y sin repetición no es una medida de rendimiento estadísticamente válida."
                  : "Las modalidades devolvieron clases distintas para esta imagen. Sin repetitions controladas esta comparación no permite afirmar cuál es correcta."
                : "La comparación está incompleta porque alguna modalidad falló. Revisa el mensaje de error en la tabla antes de concluir nada."}
            </span>
          </div>
        </section>
      )}

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Modalidad seleccionada</p>
            <h3>Configuración por defecto</h3>
          </div>
        </div>
        <div className="modality-list" role="radiogroup" aria-label="Modalidad por defecto">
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
      </section>
    </div>
  );
}
