import { useEffect, useRef, useState } from "react";
import { applyExtraRir } from "../../api/audio.js";
import {
  connectRecording,
  recordingToWav,
  releaseRecording,
} from "../../audio/recording.js";
import styles from "./Recorder.module.css";

/** Manage microphone permissions, capture and delivery of a WAV file. */
export default function Recorder({ onFile }) {
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  const mounted = useRef(false);
  const recordingRef = useRef(null);

  // Switching sessions unmounts the recorder and releases the microphone.
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      const recording = recordingRef.current;
      recordingRef.current = null;
      if (recording) {
        releaseRecording(recording).catch((err) =>
          console.error("Failed to close microphone:", err),
        );
      }
    };
  }, []);

  /** Request permission and start collection audio samples. */
  const start = async (manipulateRir) => {
    setError("");

    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      setError(
        "Recording is unavailable. Use a supported browser on localhost or HTTPS.",
      );
      return;
    }

    setStatus("requesting");
    let recording;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recording = { stream, chunks: [], length: 0, manipulateRir };

      // Permission may resolve after the user has left this session.
      if (!mounted.current) {
        await releaseRecording(recording);
        return;
      }
      recordingRef.current = recording;
      connectRecording(recording);

      stream.getAudioTracks()[0].addEventListener("ended", () => {
        if (recordingRef.current !== recording) return;
        recordingRef.current = null;
        releaseRecording(recording).catch((err) =>
          console.error("Failed to close microphone:", err),
        );
        if (mounted.current) {
          setError("The microphone disconnected unexpectedly.");
          setStatus("idle");
        }
      });

      await recording.context.resume();
      if (mounted.current && recordingRef.current === recording)
        setStatus("recording");
    } catch (err) {
      recordingRef.current = null;
      if (recording) {
        try {
          await releaseRecording(recording);
        } catch (releaseError) {
          console.error("Failed to close microphone:", releaseError);
        }
      }
      if (mounted.current) {
        setError(`Failed to start microphone: ${err.message}`);
        setStatus("idle");
      }
    }
  };

  /** Finish capture, optionally manipulate it, and add the resulting file. */
  const stop = async () => {
    const recording = recordingRef.current;
    if (!recording) return;

    recordingRef.current = null;
    setStatus("processing");

    try {
      await releaseRecording(recording);
      let wav = recordingToWav(recording);
      if (recording.manipulateRir) {
        wav = await applyExtraRir(wav);
      }

      if (mounted.current) {
        const name = recording.manipulateRir
          ? "recording-extra-rir"
          : "recording";
        onFile(
          new File([wav], `${name}-${Date.now()}.wav`, { type: "audio/wav" }),
        );
      }
    } catch (err) {
      if (mounted.current)
        setError(`Failed to process recording: ${err.message}`);
    } finally {
      if (mounted.current) setStatus("idle");
    }
  };

  return (
    <div className={styles.recorder}>
      {status === "recording" ? (
        <button type="button" className={styles.stop} onClick={stop}>
          Stop recording
        </button>
      ) : (
        <>
          <button
            type="button"
            className={styles.record}
            onClick={() => start(false)}
            disabled={status !== "idle"}
          >
            Start recording (normal)
          </button>
          <button
            type="button"
            className={styles.record}
            onClick={() => start(true)}
            disabled={status !== "idle"}
          >
            Start recording (extra RIR)
          </button>
        </>
      )}
      <span className={styles.status} role="status">
        {status === "recording" ? "Recording in progress" : ""}
      </span>
      {status === "requesting" && (
        <span role="status">Opening microphone...</span>
      )}
      {status === "processing" && (
        <span role="status">Processing recording...</span>
      )}
      <span className={styles.help}>
        An extra RIR adds reverberation to the existing recording.
      </span>
      {error && (
        <span className={styles.error} role="alert">
          {error}
        </span>
      )}
    </div>
  );
}
