import { useRef, useState } from "react";
import AsciiHeader from "./components/AsciiHeader.jsx";
import Pane from "./components/Pane.jsx";
import UploadZone from "./components/UploadZone.jsx";
import SheetPicker from "./components/SheetPicker.jsx";
import PromptInput from "./components/PromptInput.jsx";
import RunTrace from "./components/RunTrace.jsx";
import AnswerPane from "./components/AnswerPane.jsx";
import FeedbackPrompt from "./components/FeedbackPrompt.jsx";
import DownloadBar from "./components/DownloadBar.jsx";
import { uploadFile, runRequest } from "./api.js";

export default function App() {
  const [file, setFile] = useState(null);
  const [uploadInfo, setUploadInfo] = useState(null); // {path, file_type, sheets}
  const [selectedSheets, setSelectedSheets] = useState([]);
  const [uploadError, setUploadError] = useState(null);
  const [uploading, setUploading] = useState(false);

  const [requestText, setRequestText] = useState("");
  const [running, setRunning] = useState(false);
  const [traceEntries, setTraceEntries] = useState([]);
  const [finalAnswer, setFinalAnswer] = useState(null);
  const [downloads, setDownloads] = useState({});
  const [runError, setRunError] = useState(null);
  const [feedbackRounds, setFeedbackRounds] = useState(0);

  const lastPayload = useRef(null);

  const sheetsPending = uploadInfo?.sheets && uploadInfo.sheets.length > 1 && selectedSheets.length === 0;
  const canRun = requestText.trim().length > 0 && !sheetsPending && !running && !uploading;

  async function handleFileSelect(f) {
    setFile(f);
    setUploadError(null);
    setUploading(true);
    setUploadInfo(null);
    setSelectedSheets([]);
    try {
      const info = await uploadFile(f);
      setUploadInfo(info);
      // a single-sheet workbook (or a CSV, where sheets is null) needs no picker
      if (info.sheets && info.sheets.length <= 1) {
        setSelectedSheets(info.sheets);
      }
    } catch (e) {
      setUploadError(e.message);
    } finally {
      setUploading(false);
    }
  }

  function handleClearFile() {
    setFile(null);
    setUploadInfo(null);
    setSelectedSheets([]);
    setUploadError(null);
  }

  function toggleSheet(s) {
    setSelectedSheets((prev) => (prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s]));
  }

  async function executeRun(payload) {
    setRunning(true);
    setRunError(null);
    setTraceEntries([]);
    try {
      await runRequest(payload, (evt) => {
        if (evt.type === "node") {
          setTraceEntries((prev) => [...prev, { node: evt.node, update: evt.update }]);
        } else if (evt.type === "final") {
          setFinalAnswer(evt.answer || null);
          setDownloads({ notebookUrl: evt.notebook_url, csvUrl: evt.csv_url });
        } else if (evt.type === "error") {
          setRunError(evt.message);
        }
      });
    } catch (e) {
      setRunError(e.message);
    } finally {
      setRunning(false);
    }
  }

  function handleRun() {
    const payload = { request: requestText.trim() };
    if (uploadInfo?.path) {
      payload.upload_path = uploadInfo.path;
      payload.file_type = uploadInfo.file_type;
      if (selectedSheets.length) payload.selected_sheets = selectedSheets;
    }
    lastPayload.current = payload;
    setFeedbackRounds(0);
    setFinalAnswer(null);
    setDownloads({});
    executeRun(payload);
  }

  function handleRetry(feedbackText) {
    const nextRounds = feedbackRounds + 1;
    const payload = { ...lastPayload.current, user_feedback: feedbackText, feedback_rounds: nextRounds };
    setFeedbackRounds(nextRounds);
    executeRun(payload);
  }

  return (
    <div style={{ maxWidth: 880, margin: "0 auto", padding: "0 1.25rem 4rem" }}>
      <div className="crt-overlay" />
      <div className="crt-vignette" />

      <AsciiHeader />

      <Pane title="input">
        <div className="flex-col gap-md">
          <div>
            <div className="dim mt-sm" style={{ fontSize: "var(--text-sm)", marginBottom: "0.5rem" }}>
              # optional: upload a csv or excel file
            </div>
            <UploadZone file={file} onSelect={handleFileSelect} onClear={handleClearFile} disabled={running || uploading} />
            {uploading && <p className="dim mt-sm">$ uploading...</p>}
            {uploadError && <p className="err-text mt-sm">[ERR] {uploadError}</p>}
            {uploadInfo?.sheets && uploadInfo.sheets.length > 1 && (
              <SheetPicker sheets={uploadInfo.sheets} selected={selectedSheets} onToggle={toggleSheet} />
            )}
            {sheetsPending && (
              <p className="amber mt-sm" style={{ fontSize: "var(--text-sm)" }}>
                ^ select at least one sheet before running.
              </p>
            )}
          </div>

          <div>
            <div className="dim" style={{ fontSize: "var(--text-sm)", marginBottom: "0.5rem" }}>
              # your request
            </div>
            <PromptInput
              value={requestText}
              onChange={setRequestText}
              onSubmit={() => canRun && handleRun()}
              placeholder="e.g. store this file and tell me the churn rate"
              disabled={running || uploading}
            />
          </div>

          <button className="btn" disabled={!canRun} onClick={handleRun} style={{ alignSelf: "flex-start" }}>
            {running ? "running..." : "run"}
          </button>
        </div>
      </Pane>

      <Pane title="run trace">
        <RunTrace entries={traceEntries} />
        {runError && <p className="err-text mt-sm">[ERR] the run failed: {runError}</p>}
      </Pane>

      {(finalAnswer || traceEntries.length > 0) && !running && (
        <>
          <AnswerPane answer={finalAnswer} />
          <DownloadBar notebookUrl={downloads.notebookUrl} csvUrl={downloads.csvUrl} />
          {finalAnswer && (
            <FeedbackPrompt rounds={feedbackRounds} onRetry={handleRetry} disabled={running} />
          )}
        </>
      )}

      <footer className="dim mt-lg center" style={{ fontSize: "var(--text-xs)" }}>
        {"-".repeat(40)}
        <br />
        end of transmission_
      </footer>
    </div>
  );
}
