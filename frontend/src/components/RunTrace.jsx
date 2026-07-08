import AsciiBar from "./AsciiBar.jsx";

function Line({ children, tone }) {
  const cls = tone === "err" ? "err-text" : tone === "warn" ? "amber" : "";
  return <div className={`mono-wrap ${cls}`} style={{ fontSize: "var(--text-sm)" }}>{children}</div>;
}

function renderUpdate(node, update) {
  if (!update) return <Line key={`${node}-empty`}>$ {node} -- no update</Line>;
  const lines = [];

  if (update.route) {
    lines.push(
      <Line key="route">
        <span className="tag-ok">[OK]</span> supervisor -&gt; routed to <span className="glow">{update.route}</span>
        {update.reason ? <span className="dim"> ({update.reason})</span> : null}
      </Line>
    );
  }

  if (update.sql_result) {
    const r = update.sql_result;
    if (r.error) {
      lines.push(<Line key="sql-err" tone="err"><span className="tag-err">[ERR]</span> sql_agent: {r.error}</Line>);
    } else {
      lines.push(<Line key="sql-ok"><span className="tag-ok">[OK]</span> sql_agent executed query -- {(r.rows || []).length} row(s)</Line>);
      if (r.sql) {
        lines.push(
          <Line key="sql-text">
            <span className="dim">$ </span>
            <span className="mono-wrap">{r.sql}</span>
          </Line>
        );
      }
      (r.rows || []).slice(0, 5).forEach((row, i) => {
        lines.push(<Line key={`row-${i}`} tone="warn">  {JSON.stringify(row)}</Line>);
      });
      if ((r.rows || []).length > 5) {
        lines.push(<Line key="row-more" tone="warn">  ... ({r.rows.length - 5} more rows)</Line>);
      }
    }
  }

  if ("qa_ok" in update) {
    lines.push(
      update.qa_ok
        ? <Line key="qa"><span className="tag-ok">[OK]</span> qa_node -- result verified</Line>
        : <Line key="qa" tone="warn"><span className="tag-warn">[WARN]</span> qa_node -- {update.qa_feedback || "verification failed, retrying"}</Line>
    );
  }

  if ("data_qa_ok" in update) {
    lines.push(
      update.data_qa_ok
        ? <Line key="data-qa"><span className="tag-ok">[OK]</span> data_qa -- analysis verified</Line>
        : <Line key="data-qa" tone="warn"><span className="tag-warn">[WARN]</span> data_qa -- {update.data_qa_feedback || "analysis verification failed, retrying"}</Line>
    );
  }

  if (update.ingest_result) {
    const ir = update.ingest_result;
    const tables = ir.tables || [ir];
    tables.forEach((t, i) => {
      if (t.error) {
        lines.push(<Line key={`ing-err-${i}`} tone="err"><span className="tag-err">[ERR]</span> ingest {t.sheet ? `(${t.sheet}) ` : ""}-- {t.error}</Line>);
      } else if (t.table) {
        lines.push(
          <Line key={`ing-ok-${i}`}>
            <span className="tag-ok">[OK]</span> stored table <span className="glow">{t.table}</span> ({t.rows} rows)
            {t.advisor_note ? <span className="dim"> -- {t.advisor_note}</span> : null}
          </Line>
        );
      }
    });
  }

  if (update.data_result) {
    const d = update.data_result;
    if (d.error) {
      lines.push(<Line key="data-err" tone="err"><span className="tag-err">[ERR]</span> data_agent: {d.error}</Line>);
    } else {
      lines.push(<Line key="data-ok"><span className="tag-ok">[OK]</span> data_agent ran {d.n_cells || 0} cell(s) -- phases: {(d.phases || []).join(", ") || "n/a"}</Line>);
      if (d.critic) {
        const c = d.critic;
        lines.push(
          <Line key="critic">
            <span className={c.trained && c.sound ? "tag-ok" : "tag-warn"}>[{c.trained && c.sound ? "OK" : "WARN"}]</span>{" "}
            critic verdict -- trained={String(c.trained)}, sound={String(c.sound)}, {c.metric}
          </Line>
        );
        lines.push(
          <div key="critic-bar" className="mt-sm">
            <AsciiBar label="critic" value={c.trained && c.sound ? 1 : 0.35} max={1} width={20} tone={c.trained && c.sound ? "primary" : "amber"} />
          </div>
        );
      }
    }
  }

  if (update.answer) {
    lines.push(<Line key="synth"><span className="tag-ok">[OK]</span> synthesizer -- answer composed</Line>);
  }

  return lines.length ? lines : <Line key={`${node}-raw`} tone="warn">$ {node}: {JSON.stringify(update)}</Line>;
}

export default function RunTrace({ entries }) {
  return (
    <div className="flex-col gap-sm">
      {entries.length === 0 && <div className="dim">$ waiting for input_</div>}
      {entries.map((e, i) => (
        <div key={i}>{renderUpdate(e.node, e.update)}</div>
      ))}
    </div>
  );
}
