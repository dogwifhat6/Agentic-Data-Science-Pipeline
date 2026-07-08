// Design brief is explicit: "Stats shouldn't be pie charts; they should be
// progress bars [||||||||||.....]". This is that component.
export default function AsciiBar({ label, value, max = 1, width = 24, tone = "primary" }) {
  const pct = Math.max(0, Math.min(1, max === 0 ? 0 : value / max));
  const filled = Math.round(pct * width);
  const bar = "|".repeat(filled) + ".".repeat(width - filled);
  const color = tone === "amber" ? "var(--secondary)" : tone === "error" ? "var(--error)" : "var(--primary)";
  return (
    <div className="flex gap-sm" style={{ alignItems: "baseline" }}>
      {label && <span className="dim" style={{ minWidth: "8ch" }}>{label}</span>}
      <span className="ascii-bar" style={{ color }}>[{bar}]</span>
      <span className="dim">{Math.round(pct * 100)}%</span>
    </div>
  );
}
