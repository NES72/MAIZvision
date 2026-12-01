import type { AppSettings, ModalityId, ModuleItem, NavItem } from "../types";

export const CLASS_CATALOG = [
  { id: 0, label: "Roya común", modelName: "Common rust" },
  { id: 1, label: "Mancha gris", modelName: "Gray leaf spot" },
  { id: 2, label: "Hoja sana", modelName: "Healthy" },
  { id: 3, label: "Tizón de la hoja", modelName: "Leaf blight" },
  { id: 4, label: "Virus del rayado", modelName: "Maize streak virus" },
] as const;

export const MODALITIES: Array<{
  id: ModalityId;
  name: string;
  shortName: string;
  unitLabel: string;
  description: string;
  accent: string;
}> = [
  {
    id: "sequential",
    name: "Secuencial",
    shortName: "Sec.",
    unitLabel: "1 hilo",
    description: "Referencia base, sin paralelismo.",
    accent: "01",
  },
  {
    id: "openmp",
    name: "OpenMP",
    shortName: "OMP",
    unitLabel: "2 hilos",
    description: "Paralelismo de memoria compartida.",
    accent: "02",
  },
  {
    id: "mpi",
    name: "MPI",
    shortName: "MPI",
    unitLabel: "3 rangos",
    description: "Distribución entre los tres nodos.",
    accent: "03",
  },
  {
    id: "hybrid",
    name: "Híbrida",
    shortName: "Híbrida",
    unitLabel: "3 × 2",
    description: "MPI entre nodos y OpenMP por rango.",
    accent: "04",
  },
];

export const NAV_ITEMS: NavItem[] = [
  {
    id: "inicio",
    label: "Panel principal",
    icon: "dashboard",
    description: "Resumen general del sistema.",
  },
  {
    id: "analisis",
    label: "Análisis de imágenes",
    icon: "scan",
    description: "Carga una hoja para clasificarla.",
  },
  {
    id: "camara",
    label: "Cámara",
    icon: "camera",
    description: "Análisis de hojas con vídeo en directo.",
  },
  {
    id: "resultados",
    label: "Resultados",
    icon: "results",
    description: "Predicción y nivel de confianza.",
  },
  {
    id: "historial",
    label: "Historial",
    icon: "history",
    description: "Consultas y análisis anteriores.",
  },
  {
    id: "procesamiento",
    label: "Comparación",
    icon: "layers",
    description: "Modalidades de procesamiento.",
  },
  {
    id: "estadisticas",
    label: "Estadísticas",
    icon: "chart",
    description: "Tiempos, rendimiento y eficiencia.",
  },
  {
    id: "configuracion",
    label: "Configuración",
    icon: "settings",
    description: "Preferencias de la interfaz.",
  },
];

export const MODULE_ITEMS: ModuleItem[] = [
  {
    ...NAV_ITEMS[1],
    eyebrow: "Entrada",
    status: "Vista previa lista",
    tone: "neutral",
  },
  {
    ...NAV_ITEMS[2],
    eyebrow: "Vídeo en directo",
    status: "Análisis automático",
    tone: "neutral",
  },
  {
    ...NAV_ITEMS[3],
    eyebrow: "Salida",
    status: "Estructura lista",
    tone: "neutral",
  },
  {
    ...NAV_ITEMS[4],
    eyebrow: "Registro",
    status: "Sin persistencia",
    tone: "pending",
  },
  {
    ...NAV_ITEMS[5],
    eyebrow: "Rendimiento",
    status: "Selección lista",
    tone: "neutral",
  },
  {
    ...NAV_ITEMS[6],
    eyebrow: "Métricas",
    status: "Datos pendientes",
    tone: "pending",
  },
];

export const DEFAULT_SETTINGS: AppSettings = {
  apiBaseUrl: "http://localhost:8000/api",
  defaultModality: "mpi",
  reducedMotion: false,
};

export const SETTINGS_STORAGE_KEY = "maizvision.ui.settings.v1";

export const isModalityId = (value: string): value is ModalityId =>
  MODALITIES.some((modality) => modality.id === value);
