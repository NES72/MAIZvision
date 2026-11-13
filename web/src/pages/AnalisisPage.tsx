import { useRef, useState } from "react";
import { MODALITIES } from "../data/catalog";
import type { ModalityId, SelectedImage } from "../types";
import { formatBytes, formatFileType } from "../utils";
import { Badge } from "../components/Badge";
import { Icon } from "../components/Icon";
import { PageHeader } from "../components/PageHeader";

interface AnalisisPageProps {
  image: SelectedImage | null;
  onSelectImage: (file: File) => void;
  onClearImage: () => void;
  onOpenResults: () => void;
  onAnalyze: (file: File) => void;
  modality: ModalityId;
  onModalityChange: (modality: ModalityId) => void;
  analysisStatus: "idle" | "running" | "error";
  analysisError: string | null;
}

export function AnalisisPage({
  image,
  onSelectImage,
  onClearImage,
  onOpenResults,
  onAnalyze,
  modality,
  onModalityChange,
  analysisStatus,
  analysisError,
}: AnalisisPageProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    const file = files?.item(0);
    if (file) {
      onSelectImage(file);
    }
  };

  return (
    <div className="page">
      <PageHeader
        actions={
          <Badge dot tone="neutral">
            Procesamiento local
          </Badge>
        }
        description="Selecciona una fotografía de una hoja para prepararla y enviarla al motor de clasificación."
        eyebrow="Módulo de entrada"
        title="Análisis de imágenes"
      />

      <div className="split-section split-section--wide">
        <section className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Paso 1</p>
              <h3>Imagen de la hoja</h3>
            </div>
            {image && (
              <button className="button button--ghost" onClick={onClearImage} type="button">
                <Icon name="close" size={15} />
                Quitar
              </button>
            )}
          </div>

          {image ? (
            <div className="preview-block">
              <div className="preview-frame">
                <img alt="Vista previa de la hoja seleccionada" src={image.url} />
                <span className="preview-tag">
                  <Icon name="check" size={13} />
                  Vista previa local
                </span>
              </div>
              <dl className="file-meta">
                <div>
                  <dt>Archivo</dt>
                  <dd>{image.name}</dd>
                </div>
                <div>
                  <dt>Formato</dt>
                  <dd>{formatFileType(image.type)}</dd>
                </div>
                <div>
                  <dt>Tamaño</dt>
                  <dd>{formatBytes(image.size)}</dd>
                </div>
              </dl>
              <div className="note note--info">
                <Icon name="info" size={16} />
                <span>
                  La imagen está preparada en el navegador. Todavía no se ha enviado a ningún
                  modelo.
                </span>
              </div>
            </div>
          ) : (
            <button
              className={`dropzone${dragging ? " is-dragging" : ""}`}
              onClick={() => inputRef.current?.click()}
              onDragEnter={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={(event) => {
                event.preventDefault();
                setDragging(false);
              }}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                handleFiles(event.dataTransfer.files);
              }}
              type="button"
            >
              <span className="dropzone-icon">
                <Icon name="upload" size={22} />
              </span>
              <strong>Selecciona o arrastra una imagen</strong>
              <span>JPG, PNG o WebP · máximo 10 MB</span>
            </button>
          )}

          <input
            accept="image/jpeg,image/png,image/webp"
            className="visually-hidden"
            onChange={(event) => {
              handleFiles(event.target.files);
              event.target.value = "";
            }}
            ref={inputRef}
            type="file"
          />
        </section>

        <section className="card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">Paso 2</p>
              <h3>Modalidad de procesamiento</h3>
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

          <div className="note note--pending">
            <Icon name="info" size={16} />
            <span>
              La imagen se envía al backend HTTP, que ejecuta el binario C++ de la modalidad
              elegida dentro del clúster.
            </span>
          </div>

          {analysisError && (
            <div className="note note--error" role="alert">
              <Icon name="info" size={16} />
              <span>{analysisError}</span>
            </div>
          )}

          <div className="card-actions">
            <button
              className="button button--primary button--full"
              disabled={!image || analysisStatus === "running"}
              onClick={() => image && onAnalyze(image.file)}
              type="button"
            >
              {analysisStatus === "running" ? (
                <>
                  <span className="spinner" aria-hidden="true" />
                  Analizando con el motor…
                </>
              ) : (
                <>
                  <Icon name="scan" size={17} />
                  Analizar imagen
                </>
              )}
            </button>
            <button
              className="button button--secondary button--full button--spaced"
              disabled={!image}
              onClick={onOpenResults}
              type="button"
            >
              Ver resultados
            </button>
            <p className="card-hint">
              {analysisStatus === "running"
                ? "El clúster está procesando la imagen. No cierres la página."
                : image
                  ? `Se ejecutará la modalidad ${MODALITIES.find((item) => item.id === modality)?.name}.`
                  : "Selecciona una imagen para continuar."}
            </p>
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Flujo previsto</p>
            <h3>Cómo se procesará la imagen</h3>
          </div>
        </div>
        <ol className="flow-steps">
          <li>
            <span className="flow-index">01</span>
            <strong>Lectura</strong>
            <small>OpenCV decodifica la imagen en RGB.</small>
          </li>
          <li>
            <span className="flow-index">02</span>
            <strong>Preprocesamiento</strong>
            <small>Reescalado a 224 × 224 y normalización.</small>
          </li>
          <li>
            <span className="flow-index">03</span>
            <strong>Inferencia</strong>
            <small>ONNX Runtime con MobileNetV3-Small.</small>
          </li>
          <li>
            <span className="flow-index">04</span>
            <strong>Resultado</strong>
            <small>Clase y confianza de la predicción.</small>
          </li>
        </ol>
      </section>
    </div>
  );
}
