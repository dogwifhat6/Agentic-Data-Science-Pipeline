// Renders as a checklist, matching the shell-metaphor status glyphs used
// throughout: [x] selected, [ ] not selected.
export default function SheetPicker({ sheets, selected, onToggle }) {
  return (
    <div className="flex-col gap-sm mt-sm">
      <div className="amber">
        # workbook has {sheets.length} sheets -- select which to use:
      </div>
      {sheets.map((s) => {
        const checked = selected.includes(s);
        return (
          <label
            key={s}
            className="flex gap-sm glitch-hover"
            style={{ alignItems: "center", cursor: "pointer", userSelect: "none" }}
          >
            <input
              type="checkbox"
              checked={checked}
              onChange={() => onToggle(s)}
              style={{ display: "none" }}
            />
            <span className={checked ? "glow" : "dim"}>[{checked ? "x" : " "}]</span>
            <span className={checked ? "" : "dim"}>{s}</span>
          </label>
        );
      })}
    </div>
  );
}
