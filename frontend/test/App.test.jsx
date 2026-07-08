import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../src/App.jsx";

function ndjsonResponse(lines) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const line of lines) {
        controller.enqueue(encoder.encode(JSON.stringify(line) + "\n"));
      }
      controller.close();
    },
  });
  return { ok: true, body: stream, text: async () => "" };
}

describe("App (terminal UI)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the ascii header and shell prompt, Run disabled with no request text", async () => {
    render(<App />);
    // the ASCII logo itself renders synchronously (no animation)
    expect(screen.getByTestId("ascii-logo")).toBeInTheDocument();
    // the tagline underneath types in character-by-character -- wait for it
    await waitFor(() => expect(screen.getByText(/telecom multi-agent data assistant/i)).toBeInTheDocument(), {
      timeout: 3000,
    });
    const runBtn = screen.getByRole("button", { name: /run/i });
    expect(runBtn).toBeDisabled();
  });

  it("enables Run once request text is typed", async () => {
    render(<App />);
    const input = screen.getByPlaceholderText(/store this file/i);
    await userEvent.type(input, "what is the churn rate?");
    const runBtn = screen.getByRole("button", { name: /run/i });
    expect(runBtn).not.toBeDisabled();
  });

  it("uploads a CSV and shows [OK] + filename", async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ path: "/uploads/churn.csv", file_type: "csv", sheets: null }),
    });
    render(<App />);
    const file = new File(["a,b\n1,2"], "churn.csv", { type: "text/csv" });
    const fileInput = document.querySelector('input[type="file"]');
    await userEvent.upload(fileInput, file);

    await waitFor(() => expect(screen.getByText("churn.csv")).toBeTruthy());
    expect(screen.getByText("[OK]")).toBeTruthy();
    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining("/api/upload"),
      expect.objectContaining({ method: "POST" })
    );
  });

  it("shows the sheet picker for a multi-sheet Excel upload and blocks Run until one is picked", async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ path: "/uploads/wb.xlsx", file_type: "excel", sheets: ["Orders", "Notes"] }),
    });
    render(<App />);
    const file = new File(["x"], "wb.xlsx");
    const fileInput = document.querySelector('input[type="file"]');
    await userEvent.upload(fileInput, file);

    await waitFor(() => expect(screen.getByText("Orders")).toBeTruthy());
    expect(screen.getByText(/select at least one sheet/i)).toBeTruthy();

    const requestInput = screen.getByPlaceholderText(/store this file/i);
    await userEvent.type(requestInput, "store these sheets");
    // Run must STILL be disabled -- sheets picked take priority over having request text
    expect(screen.getByRole("button", { name: /run/i })).toBeDisabled();

    await userEvent.click(screen.getByText("Orders"));
    expect(screen.getByRole("button", { name: /run/i })).not.toBeDisabled();
  });

  it("streams a run, renders trace + answer, then retries with feedback and shows the corrected answer", async () => {
    const firstRunLines = [
      { type: "node", node: "supervisor", update: { route: "sql", reason: "data question" } },
      { type: "node", node: "sql", update: { sql_result: { sql: "SELECT ...", rows: [{ rate: 0.99 }], error: null } } },
      { type: "node", node: "qa", update: { qa_ok: true } },
      { type: "node", node: "synthesizer", update: { answer: "The churn rate is 0.99" } },
      { type: "final", answer: "The churn rate is 0.99", notebook_url: "/api/download/notebook/session_x.ipynb", csv_url: null },
    ];
    const retryLines = [
      { type: "node", node: "supervisor", update: { route: "sql", reason: "retry" } },
      { type: "node", node: "sql", update: { sql_result: { sql: "SELECT ...", rows: [{ rate: 0.427 }], error: null } } },
      { type: "node", node: "synthesizer", update: { answer: "The churn rate is 0.427" } },
      { type: "final", answer: "The churn rate is 0.427", notebook_url: null, csv_url: null },
    ];

    let call = 0;
    global.fetch = vi.fn().mockImplementation((url) => {
      if (String(url).includes("/api/run")) {
        call += 1;
        return Promise.resolve(ndjsonResponse(call === 1 ? firstRunLines : retryLines));
      }
      throw new Error("unexpected fetch: " + url);
    });

    render(<App />);
    const input = screen.getByPlaceholderText(/store this file/i);
    await userEvent.type(input, "what is the churn rate?");
    await userEvent.click(screen.getByRole("button", { name: /run/i }));

    await waitFor(() => expect(screen.getByText(/The churn rate is 0.99/)).toBeTruthy());
    expect(screen.getByText(/routed to/i)).toBeTruthy();
    expect(screen.getByText("notebook.ipynb")).toBeTruthy(); // download link rendered

    // feedback retry
    const feedbackInput = screen.getByPlaceholderText(/double-check the sql/i);
    await userEvent.type(feedbackInput, "that rate looks too high");
    await userEvent.click(screen.getByRole("button", { name: /retry with feedback/i }));

    await waitFor(() => expect(screen.getByText(/The churn rate is 0.427/)).toBeTruthy());
    expect(global.fetch).toHaveBeenCalledTimes(2);
    const secondCallBody = JSON.parse(global.fetch.mock.calls[1][1].body);
    expect(secondCallBody.user_feedback).toBe("that rate looks too high");
    expect(secondCallBody.feedback_rounds).toBe(1);
    expect(secondCallBody.request).toBe("what is the churn rate?"); // original request preserved
  });
});
