import { useState } from "react";
import Cursor from "./Cursor.jsx";

// "No box. Just a prompt `user@acme:~$` followed by the input field."
export default function PromptInput({
  value, onChange, onSubmit, placeholder, promptLabel = "user@agent:~$", disabled,
}) {
  const [focused, setFocused] = useState(false);
  return (
    <div className="shell-input-row">
      <span className="shell-prompt-label glow-amber">{promptLabel}</span>
      <span style={{ position: "relative", flex: 1, minWidth: 0 }}>
        <input
          className="shell-input"
          style={{ width: "100%" }}
          value={value}
          disabled={disabled}
          placeholder={placeholder}
          onChange={(e) => onChange(e.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !disabled) onSubmit?.();
          }}
        />
        {focused && !disabled && (
          <span style={{ position: "absolute", left: `${value.length}ch`, top: 0 }}>
            <Cursor />
          </span>
        )}
      </span>
    </div>
  );
}
