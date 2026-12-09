import styles from "./TopBar.module.css";

/** Display the application title. */
export default function TopBar() {
  return (
    <header className={styles.topbar}>
      <h1 className={styles.title}>RIR Spoofing Detection</h1>
    </header>
  );
}
