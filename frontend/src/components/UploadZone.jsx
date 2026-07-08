import { useRef, useState } from "react";
import { UploadCloud, FileText, X } from "lucide-react";

// Styled as a command invocation rather than a conventional drop-zone graphic:
// "> upload --file=<none> --accept=csv,xlsx"
export default function UploadZone({ file, onSelect, onClear, disabled }) {
  const inputRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (files) => {
    if (files && files[0]) onSelect(files[0]);
  };

  const openFilePicker = () => {
    if (disabled) return;
    // Reset the input value so re-selecting the same file still triggers onChange
    if (inputRef.current) inputRef.current.value = "";
    inputRef.current?.click();
  };

  return (
    <div
      className="flex-col gap-sm"
      style={{
        border: `1px dashed ${dragOver ? "var(--primary)" : "var(--border)"}`,
        padding: "1rem",
        cursor: disabled ? "not-allowed" : "pointer",
      }}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (!disabled) handleFiles(e.dataTransfer.files);
      }}
      onClick={() => !file && openFilePicker()}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".csv,.xlsx,.xls"
        style={{ display: "none" }}
        onChange={(e) => handleFiles(e.target.files)}
        disabled={disabled}
      />
      {!file ? (
        <div className="flex gap-sm center" style={{ alignItems: "center", justifyContent: "center", padding: "0.5rem 0" }}>
          <UploadCloud size={16} strokeWidth={2} />
          <span className="dim">
            $ upload --file=&lt;none&gt; --accept=csv,xlsx --or drag file here
          </span>
        </div>
      ) : (
        <div className="flex gap-sm" style={{ alignItems: "center", justifyContent: "space-between" }}>
          <span className="flex gap-sm" style={{ alignItems: "center", minWidth: 0 }}>
            <FileText size={16} strokeWidth={2} style={{ flexShrink: 0 }} />
            <span className="glow" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{file.name}</span>
            <span className="tag-ok" style={{ flexShrink: 0 }}>[OK]</span>
          </span>
          <div className="flex gap-sm" style={{ flexShrink: 0 }}>
            {!disabled && (
              <button
                className="btn"
                style={{ padding: "0.15rem 0.5rem", fontSize: "var(--text-xs)" }}
                onClick={(e) => {
                  e.stopPropagation();
                  openFilePicker();
                }}
              >
                change
              </button>
            )}
            {!disabled && (
              <button
                className="btn btn-error"
                style={{ padding: "0.15rem 0.4rem" }}
                onClick={(e) => {
                  e.stopPropagation();
                  onClear();
                }}
                aria-label="remove file"
              >
                <X size={12} strokeWidth={2} />
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
