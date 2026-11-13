import { NAV_ITEMS } from "../data/catalog";
import type { BackendHealth, ViewId } from "../types";
import { Icon } from "./Icon";
import { Logo } from "./Logo";

interface SidebarProps {
  currentView: ViewId;
  onNavigate: (view: ViewId) => void;
  open: boolean;
  onClose: () => void;
  health: BackendHealth | null;
}

export function Sidebar({ currentView, onNavigate, open, onClose, health }: SidebarProps) {
  const primaryItems = NAV_ITEMS.slice(0, 4);
  const systemItems = NAV_ITEMS.slice(4);
  const backendOnline = health !== null && health.status === "ok";

  const renderItem = (item: (typeof NAV_ITEMS)[number]) => (
    <button
      aria-current={currentView === item.id ? "page" : undefined}
      className={`nav-item${currentView === item.id ? " is-active" : ""}`}
      key={item.id}
      onClick={() => onNavigate(item.id)}
      type="button"
    >
      <Icon name={item.icon} size={18} />
      <span>{item.label}</span>
      {currentView === item.id && <span className="nav-active-dot" aria-hidden="true" />}
    </button>
  );

  return (
    <>
      <button
        aria-label="Cerrar menú"
        className={`sidebar-scrim${open ? " is-visible" : ""}`}
        onClick={onClose}
        tabIndex={open ? 0 : -1}
        type="button"
      />
      <aside className={`sidebar${open ? " is-open" : ""}`} id="app-sidebar">
        <div className="sidebar-top">
          <Logo />
          <button
            aria-label="Cerrar menú"
            className="icon-button sidebar-close"
            onClick={onClose}
            type="button"
          >
            <Icon name="close" size={18} />
          </button>
        </div>

        <div className="workspace-chip">
          <span className="workspace-icon">
            <Icon name="cpu" size={16} />
          </span>
          <span>
            <strong>Entorno local</strong>
            <small>Ubuntu 24.04 · Docker</small>
          </span>
        </div>

        <nav className="nav" aria-label="Navegación principal">
          <p className="nav-label">Espacio de trabajo</p>
          {primaryItems.map(renderItem)}
          <p className="nav-label nav-label--spaced">Sistema</p>
          {systemItems.map(renderItem)}
        </nav>

        <div className="sidebar-bottom">
          <div className="connection-card">
            <div className="connection-heading">
              <span
                className={`status-dot ${backendOnline ? "status-dot--ready" : "status-dot--pending"}`}
                aria-hidden="true"
              />
              <strong>{backendOnline ? "Backend conectado" : "Backend no conectado"}</strong>
            </div>
            <p>
              {backendOnline
                ? `Motor C++ disponible con ${health?.model.available ? "el modelo" : "sin modelo"} cargado.`
                : "La interfaz está lista. La API HTTP se integrará en la siguiente fase."}
            </p>
            <span className="connection-phase">Fase 27 · Backend HTTP</span>
          </div>
        </div>
      </aside>
    </>
  );
}
