import TypewriterText from "./TypewriterText.jsx";

const LOGO = String.raw`
 _____ _____ _     _____ ____ ___  __  __       _____ ____    _    
|_   _| ____| |   | ____/ ___/ _ \|  \/  |     | ____|  _ \  / \   
  | | |  _| | |   |  _|| |  | | | | |\/| |_____|  _| | | | |/ _ \  
  | | | |___| |___| |__| |__| |_| | |  | |_____| |___| |_| / ___ \ 
  |_| |_____|_____|_____\____\___/|_|  |_|     |_____|____/_/   \_\
`;

export default function AsciiHeader() {
  return (
    <header className="mt-lg mono-wrap">
      <pre
        className="glow"
        data-testid="ascii-logo"
        style={{
          color: "var(--primary)",
          fontSize: "clamp(0.5rem, 2vw, 0.85rem)",
          lineHeight: 1.1,
          margin: 0,
          overflowX: "auto",
        }}
        aria-hidden="true"
      >
        {LOGO}
      </pre>
      <div className="ascii-divider">{"=".repeat(60)}</div>
      <p className="dim" style={{ fontSize: "var(--text-sm)" }}>
        <TypewriterText text="telecom multi-agent data assistant -- v1.0.0" speedMs={22} />
      </p>
      <div className="ascii-divider">{"=".repeat(60)}</div>
    </header>
  );
}
