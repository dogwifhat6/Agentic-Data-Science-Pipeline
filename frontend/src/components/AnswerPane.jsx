import Pane from "./Pane.jsx";

export default function AnswerPane({ answer }) {
  return (
    <Pane title="answer">
      {answer ? (
        <p className="glow mono-wrap" style={{ margin: 0, fontSize: "var(--text-lg)" }}>
          {answer}
        </p>
      ) : (
        <p className="dim" style={{ margin: 0 }}>no answer produced.</p>
      )}
    </Pane>
  );
}
