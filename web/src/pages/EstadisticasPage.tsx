import { useMemo } from "react";
import { MODALITIES } from "../data/catalog";
import { translateClassName } from "../utils";
import type { AnalysisRecord, ModalityId } from "../types";
import { Badge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { Icon } from "../components/Icon";
import { PageHeader } from "../components/PageHeader";

interface EstadisticasPageProps {
  history: AnalysisRecord[];
}

interface Distribution {
  key: string;
  label: string;
  count: number;
  percentage: number;
}

const buildDistribution = (
  records: AnalysisRecord[],
  keyOf: (record: AnalysisRecord) => string,
  labelOf: (key: string) => string,
): Distribution[] => {
  const counts = new Map<string, number>();
  records.forEach((record) => {
    const key = keyOf(record);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  });
  const total = records.length || 1;
  return [...counts.entries()]
    .map(([key, count]) => ({
      key,
      label: labelOf(key),
      count,
      percentage: (count / total) * 100,
    }))
    .sort((left, right) => right.count - left.count);
};

export function EstadisticasPage({ history }: EstadisticasPageProps) {
  const statistics = useMemo(() => {
    const total = history.length;
    const averageConfidence =
      total > 0
        ? history.reduce((sum, record) => sum + record.confidence, 0) / total
        : 0;
    const averageWorkMs =
      total > 0 ? history.reduce((sum, record) => sum + record.workMs, 0) / total : 0;
    const averageWallMs =
      total > 0 ? history.reduce((sum, record) => sum + record.wallMs, 0) / total : 0;
    const byClass = buildDistribution(
      history,
      (record) => String(record.classId),
      (key) => translateClassName(history.find((record) => String(record.classId) === key)?.className ?? key),
    );
    const byModality = buildDistribution(
      history,
      (record) => record.mode,
      (key) => MODALITIES.find((item) => item.id === (key as ModalityId))?.name ?? key,
    );
    const mostUsedModality = byModality[0];
    return {
      total,
      averageConfidence,
      averageWorkMs,
      averageWallMs,
      byClass,
      byModality,
      mostUsedModality,
      cameraCount: history.filter((record) => record.source === "camera").length,
      fileCount: history.filter((record) => record.source === "file").length,
    };
  }, [history]);

  const hasData = statistics.total > 0;

  return (
    <div className="page">
      <PageHeader
        actions={
          hasData ? (
            <Badge dot tone="neutral">
              {statistics.total} análisis
            </Badge>
          ) : (
            <Badge dot tone="pending">
              Sin datos de sesión
            </Badge>
          )
        }
        description="Resumen de los análisis ejecutados desde esta interfaz a partir del historial real."
        eyebrow="Módulo de métricas"
        title="Estadísticas"
      />

      {!hasData ? (
        <section className="card">
          <EmptyState
            description="Cuando analices imágenes desde el módulo de archivos o desde la cámara, las estadísticas se calcularán con esos resultados."
            icon="chart"
            title="Todavía no hay análisis registrados"
          />
        </section>
      ) : (
        <>
          <section className="metric-grid metric-grid--stats">
            <div className="metric-tile metric-tile--large">
              <span className="metric-label">Análisis realizados</span>
              <span className="metric-value metric-value--xl">{statistics.total}</span>
              <span className="metric-hint">
                {statistics.fileCount} por archivo · {statistics.cameraCount} por cámara
              </span>
            </div>
            <div className="metric-tile metric-tile--large">
              <span className="metric-label">Confianza promedio</span>
              <span className="metric-value metric-value--xl">
                {(statistics.averageConfidence * 100).toFixed(2)}%
              </span>
              <span className="metric-hint">Sobre los análisis de esta sesión</span>
            </div>
            <div className="metric-tile metric-tile--large">
              <span className="metric-label">Tiempo medio de trabajo</span>
              <span className="metric-value metric-value--xl">
                {statistics.averageWorkMs.toFixed(2)}
              </span>
              <span className="metric-hint">ms por análisis</span>
            </div>
            <div className="metric-tile metric-tile--large">
              <span className="metric-label">Modalidad más usada</span>
              <span className="metric-value metric-value--xl metric-value--text">
                {statistics.mostUsedModality?.label ?? "—"}
              </span>
              <span className="metric-hint">
                {statistics.mostUsedModality
                  ? `${statistics.mostUsedModality.count} análisis`
                  : "sin datos"}
              </span>
            </div>
          </section>

          <div className="split-section split-section--wide">
            <section className="card">
              <div className="card-heading">
                <div>
                  <p className="eyebrow">Predicciones</p>
                  <h3>Distribución por clase</h3>
                </div>
                <Badge>Historial real</Badge>
              </div>
              <ul className="distribution-list">
                {statistics.byClass.map((item) => (
                  <li key={item.key}>
                    <span className="distribution-label">{item.label}</span>
                    <span className="distribution-track">
                      <span className="distribution-bar" style={{ width: `${item.percentage}%` }} />
                    </span>
                    <span className="distribution-value">
                      {item.count} · {item.percentage.toFixed(1)}%
                    </span>
                  </li>
                ))}
              </ul>
            </section>

            <section className="card">
              <div className="card-heading">
                <div>
                  <p className="eyebrow">Procesamiento</p>
                  <h3>Distribución por modalidad</h3>
                </div>
                <Badge>Historial real</Badge>
              </div>
              <ul className="distribution-list">
                {statistics.byModality.map((item) => (
                  <li key={item.key}>
                    <span className="distribution-label">{item.label}</span>
                    <span className="distribution-track">
                      <span className="distribution-bar" style={{ width: `${item.percentage}%` }} />
                    </span>
                    <span className="distribution-value">
                      {item.count} · {item.percentage.toFixed(1)}%
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          </div>

          <section className="card">
            <div className="card-heading">
              <div>
                <p className="eyebrow">Tiempos</p>
                <h3>Rendimiento medio registrado</h3>
              </div>
            </div>
            <div className="metric-grid">
              <div className="metric-tile">
                <span className="metric-label">Tiempo de trabajo</span>
                <span className="metric-value">{statistics.averageWorkMs.toFixed(2)} ms</span>
                <span className="metric-hint">Media de las modality ejecutadas</span>
              </div>
              <div className="metric-tile">
                <span className="metric-label">Tiempo total</span>
                <span className="metric-value">{statistics.averageWallMs.toFixed(2)} ms</span>
                <span className="metric-hint">Incluye carga del modelo y E/S</span>
              </div>
              <div className="metric-tile">
                <span className="metric-label">Confianza máxima</span>
                <span className="metric-value">
                  {(Math.max(...history.map((record) => record.confidence)) * 100).toFixed(2)}%
                </span>
                <span className="metric-hint">Mejor caso registrado</span>
              </div>
              <div className="metric-tile">
                <span className="metric-label">Confianza mínima</span>
                <span className="metric-value">
                  {(Math.min(...history.map((record) => record.confidence)) * 100).toFixed(2)}%
                </span>
                <span className="metric-hint">Peor caso registrado</span>
              </div>
            </div>
          </section>
        </>
      )}

      <section className="card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">Alcance</p>
            <h3>Qué miden estas estadísticas</h3>
          </div>
        </div>
        <div className="note note--info">
          <Icon name="info" size={16} />
          <span>
            Estas cifras describen únicamente los análisis ejecutados desde esta interfaz, con las
            imágenes que el usuario ha enviado. No representan la precisión general del modelo,
            que se evalúa sobre el conjunto de validación completo del proyecto.
          </span>
        </div>
      </section>
    </div>
  );
}
