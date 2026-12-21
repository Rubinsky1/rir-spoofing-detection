import captureUrl from "./capture.js?url&no-inline";
import { MAX_UPLOAD_BYTES } from "../api/contract.js";
import { encodeWav, WAV_HEADER_BYTES } from "./wav.js";

/**
 * The stream arrives first. The audio nodes can be missing if setup fails.
 * @typedef {object} Recording
 * @property {MediaStream} stream
 * @property {Float32Array[]} chunks Mono samples in capture order.
 * @property {number} length Total samples across the chunks.
 * @property {boolean} manipulateRir
 * @property {AudioContext} [context]
 * @property {MediaStreamAudioSourceNode} [source]
 * @property {AudioWorkletNode} [processor]
 */

/**
 * Release the microphone even if only part of the audio graph was connected.
 * @param {Recording} recording
 */
export async function releaseRecording(recording) {
  if (recording.processor) {
    recording.processor.port.close();
    recording.processor.disconnect();
  }
  recording.source?.disconnect();
  recording.stream.getTracks().forEach((track) => track.stop());

  if (recording.context && recording.context.state !== "closed") {
    await recording.context.close();
  }
}

/**
 * Connect the microphone to a PCM capture node.
 * @param {Recording} recording
 * @param {(message: string) => void} onInterrupted
 */
export async function connectRecording(recording, onInterrupted) {
  recording.stream.getAudioTracks()[0].addEventListener(
    "ended",
    () => {
      onInterrupted("The microphone disconnected unexpectedly.");
    },
    { once: true },
  );

  const context = new AudioContext();
  recording.context = context;
  await context.audioWorklet.addModule(captureUrl);
  // A session switch can close the microphone while the module loads.
  if (context.state === "closed") return;

  const source = context.createMediaStreamSource(recording.stream);
  const processor = new AudioWorkletNode(context, "capture", {
    channelCount: 1,
    channelCountMode: "explicit",
    numberOfOutputs: 0,
  });
  recording.source = source;
  recording.processor = processor;
  processor.onprocessorerror = () =>
    onInterrupted("Microphone capture failed.");
  processor.port.onmessage = ({ data: samples }) => {
    const length = recording.length + samples.length;
    if (WAV_HEADER_BYTES + length * 2 > MAX_UPLOAD_BYTES) {
      onInterrupted("The recording exceeds 100 MiB.");
      return;
    }
    recording.chunks.push(samples);
    recording.length = length;
  };
  source.connect(processor);
  await context.resume();
}

/**
 * Encode the captured mono samples at the microphone context's sample rate.
 * @param {Recording} recording
 */
export function recordingToWav(recording) {
  if (!recording.context || !recording.length)
    throw new Error("The recording contains no audio.");
  if (WAV_HEADER_BYTES + recording.length * 2 > MAX_UPLOAD_BYTES) {
    throw new Error("The recording exceeds 100 MiB.");
  }

  return encodeWav(recording.chunks, recording.context.sampleRate);
}
