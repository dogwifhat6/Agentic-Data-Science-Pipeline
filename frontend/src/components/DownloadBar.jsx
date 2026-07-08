import { Download } from "lucide-react";
import { downloadUrl } from "../api.js";

export default function DownloadBar({ notebookUrl, csvUrl }) {
  if (!notebookUrl && !csvUrl) return null;
  return (
    <div className="flex gap-md mt-md" style={{ flexWrap: "wrap" }}>
      {notebookUrl && (
        <a
          className="btn"
          href={downloadUrl(notebookUrl)}
          download
          style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", textDecoration: "none", whiteSpace: "nowrap" }}
        >
          <Download size={12} strokeWidth={2} style={{ flexShrink: 0 }} />
          <span>notebook.ipynb</span>
        </a>
      )}
      {csvUrl && (
        <a
          className="btn"
          href={downloadUrl(csvUrl)}
          download
          style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", textDecoration: "none", whiteSpace: "nowrap" }}
        >
          <Download size={12} strokeWidth={2} style={{ flexShrink: 0 }} />
          <span>dataset.csv</span>
        </a>
      )}
    </div>
  );
}
