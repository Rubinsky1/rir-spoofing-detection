import { useEffect, useRef, useState } from "react";
import { applyExtraRir } from "../api/audio.js";
import {
  connectRecording,
  recordingToWav,
  releaseRecording,
} from "../audio/recording.js";

/** @typedef {import("../audio/recording.js").Recording} Recording */

/**
 * Clean up after a device error or a session switch.
 * @param {Recording} recording
 */
function discard(recording) {
  releaseRecording(recording).catch((error) =>
    console.error("Failed to close microphone:", error),
  );
}

/**
 * Manage microphone permission, capture and delivery to the current session.
 * @param {(file: File) => void} onFile
 */
export function useRecorder(onFile) {
  const [status, setStatus] = useState("idle");
  const [upload, setUpload] = useState();
  const [error, setError] = useState("");
  const mounted = useRef(false);
  /** @type {import("react").RefObject<Recording | null>} */
  const recordingRef = useRef(null);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (recordingRef.current) discard(recordingRef.current);
      recordingRef.current = null;
    };
  }, []);

  /**
   * Request permission and start collecting mono samples.
   * @param {boolean} manipulateRir Add a room response when recording stops.
   */
  async function start(manipulateRir) {
    setError("");
    if (
      !navigator.mediaDevices?.getUserMedia ||
      !window.AudioWorkletNode ||
      !window.AudioContext
    ) {
      setError(
        "Recording is unavailable. Use a supported browser on localhost or HTTPS",
      );
      return;
    }

    setStatus("requesting");
    /** @type {Recording | undefined} */
    let recording;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recording = { stream, chunks: [], length: 0, manipulateRir };

      // Permission may arrive after the user has switched sessions.
      if (!mounted.current) {
        discard(recording);
        return;
      }

      recordingRef.current = recording;
      await connectRecording(recording, (message) => {
        if (recordingRef.current !== recording) return;
        recordingRef.current = null;
        discard(recording);
        setError(message);
        setStatus("idle");
      });

      if (recordingRef.current === recording) setStatus("recording");
    } catch (error) {
      if (!mounted.current || (recording && recordingRef.current !== recording))
        return;
      recordingRef.current = null;
      if (recording) discard(recording);
      setError(`Failed to start microphone: ${error.message}`);
      setStatus("idle");
    }
  }

  /** Close the microphone before encoding or uploading the recording. */
  async function stop() {
    const recording = recordingRef.current;
    if (!recording) return;

    recordingRef.current = null;
    setStatus("processing");
    try {
      await releaseRecording(recording);
      if (!mounted.current) return;

      let wav = recordingToWav(recording);
      if (recording.manipulateRir) wav = await applyExtraRir(wav, setUpload);

      if (!mounted.current) return;
      const name = recording.manipulateRir
        ? "recording-extra-rir"
        : "recording";
      onFile(
        new File([wav], `${name}-${Date.now()}.wav`, { type: "audio/wav" }),
      );
    } catch (error) {
      if (mounted.current)
        setError(`Failed to process recording: ${error.message}`);
    } finally {
      if (mounted.current) {
        setUpload(undefined);
        setStatus("idle");
      }
    }
  }

  return { status, upload, error, start, stop };
}
