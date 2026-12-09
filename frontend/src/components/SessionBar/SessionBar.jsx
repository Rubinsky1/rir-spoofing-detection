import { sessionStatus } from "../../hooks/useSessions.js";
import styles from "./SessionBar.module.css";

const STATUS_LABEL = {
  idle: "Not analysed",
  analysing: "Analysing…",
  done: "Done",
  error: "Error",
};

/** List sessions and allow switching, adding or closing them. */
export default function SessionBar({
  sessions,
  activeId,
  onSelect,
  onAdd,
  onRemove,
}) {
  return (
    <nav className={styles.bar}>
      <button className={styles.add} onClick={onAdd}>
        + New session
      </button>
      <ul className={styles.list}>
        {sessions.map((session) => {
          const status = sessionStatus(session);

          return (
            <li
              key={session.id}
              className={`${styles.item} ${session.id === activeId ? styles.active : ""}`}
              onClick={() => onSelect(session.id)}
            >
              <div className={styles.info}>
                <span className={styles.name}>{session.name}</span>
                <span className={`${styles.status} ${styles[status]}`}>
                  {STATUS_LABEL[status]} · {session.items.length}{" "}
                  {session.items.length === 1 ? "file" : "files"}
                </span>
              </div>
              <button
                className={styles.remove}
                title="Close session"
                onClick={(event) => {
                  // Closing a session should not also select it.
                  event.stopPropagation();
                  onRemove(session.id);
                }}
              >
                ×
              </button>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
