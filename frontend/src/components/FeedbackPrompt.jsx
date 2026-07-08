import { useState } from "react";
import PromptInput from "./PromptInput.jsx";

const MAX_ROUNDS = 3;

export default function FeedbackPrompt({ rounds, onRetry, disabled }) {
  const [text, setText] = useState("");

  if (rounds >= MAX_ROUNDS) {
    return (
      <p className="dim mt-md" style={{ fontSize: "var(--text-sm)" }}>
        # already retried {rounds}x -- try rephrasing the original request instead.
      </p>
    );
  }

  return (
    <div className="mt-md flex-col gap-sm">
      <div className="ascii-divider">{"-".repeat(60)}</div>
      <span className="dim" style={{ fontSize: "var(--text-sm)" }}>
        # not right? tell it what's wrong:
      </span>
      <PromptInput
        promptLabel="feedback~$"
        value={text}
        onChange={setText}
        placeholder="e.g. the churn rate looks too high, double-check the sql"
        disabled={disabled}
        onSubmit={() => {
          if (text.trim()) {
            onRetry(text.trim());
            setText("");
          }
        }}
      />
      <button
        className="btn btn-amber"
        disabled={disabled || !text.trim()}
        onClick={() => {
          onRetry(text.trim());
          setText("");
        }}
        style={{ alignSelf: "flex-start" }}
      >
        retry with feedback
      </button>
    </div>
  );
}
