// A "window" pane: title bar + bordered body, matching the tmux/vim-split feel.
export default function Pane({ title, children, tone = "primary", className = "" }) {
  const border = tone === "amber" ? "var(--secondary)" : tone === "error" ? "var(--error)" : "var(--border)";
  return (
    <div className={`pane ${className}`} style={{ borderColor: border }}>
      {title && (
        <div className="pane-title" style={{ background: border }}>
          {`+--- ${title.toUpperCase()} `.padEnd(48, "-") + "+"}
        </div>
      )}
      <div className="pane-body">{children}</div>
    </div>
  );
}
