import styles from "./ResultCard.module.css";

/** Display the classification and uncalibrated spoofing score. */
export default function ResultCard({ name, result }) {
  const { manipulated, score } = result;

  return (
    <div className={styles.card}>
      <div className={styles.name}>{name}</div>
      <div className={styles.row}>
        <span>Prediction</span>
        <strong className={manipulated ? styles.bad : styles.good}>
          {manipulated ? "Spoofed" : "Real"}
        </strong>
      </div>
      <div className={styles.row}>
        <span>Model score (spoofing)</span>
        <strong>{score.toFixed(1)}%</strong>
      </div>
      <div className={styles.bar}>
        <div
          className={`${styles.fill} ${manipulated ? styles.fillBad : ""}`}
          style={{ width: `${score}%` }}
        />
      </div>
    </div>
  );
}
