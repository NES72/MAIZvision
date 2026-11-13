import { Icon } from "./Icon";

interface TopbarProps {
  sectionLabel: string;
  onMenu: () => void;
}

export function Topbar({ sectionLabel, onMenu }: TopbarProps) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          aria-controls="app-sidebar"
          aria-label="Abrir menú"
          className="icon-button menu-button"
          onClick={onMenu}
          type="button"
        >
          <Icon name="menu" size={20} />
        </button>
        <div className="breadcrumb" aria-label="Ruta actual">
          <span>MaízVision</span>
          <Icon name="chevron" size={13} />
          <strong>{sectionLabel}</strong>
        </div>
      </div>
      <div className="topbar-right">
        <span className="local-status">
          <span className="status-dot status-dot--ready" aria-hidden="true" />
          Interfaz local
        </span>
        <span className="topbar-divider" aria-hidden="true" />
        <span className="user-chip" title="Entorno de desarrollo">
          MV
        </span>
      </div>
    </header>
  );
}
