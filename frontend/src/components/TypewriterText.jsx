import { useEffect, useState } from "react";

// "Headlines should appear character-by-character." Renders `text` progressively,
// then leaves a permanent blinking cursor at the end.
export default function TypewriterText({ text, speedMs = 28, className = "", onDone }) {
  const [shown, setShown] = useState("");

  useEffect(() => {
    setShown("");
    let i = 0;
    const id = setInterval(() => {
      i += 1;
      setShown(text.slice(0, i));
      if (i >= text.length) {
        clearInterval(id);
        onDone?.();
      }
    }, speedMs);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text]);

  return (
    <span className={className}>
      {shown}
      <span className="cursor-block" aria-hidden="true" />
    </span>
  );
}
