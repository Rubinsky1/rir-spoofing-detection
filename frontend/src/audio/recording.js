import { MAX_UPLOAD_BYTES } from "../../../shared/audioApi.mjs";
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
 * @property {ScriptProcessorNode} [processor]
 */

/**
 * Release the microphone even if only part of the audio graph was connected.
 * @param {Recording} recording
 */
export async function releaseRecording(recording) {
  if (recording.processor) {
    recording.processor.onaudioprocess = null;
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
export function connectRecording(recording, onInterrupted) {
  recording.stream.getAudioTracks()[0].addEventListener(
    "ended",
    () => {
      onInterrupted("The microphone disconnected unexpectedly.");
    },
    { once: true },
  );

  recording.context = new AudioContext();
  recording.source = recording.context.createMediaStreamSource(
    recording.stream,
  );

  // Capture PCM directly to avoid browser-specific encoded recording formats.
  recording.processor = recording.context.createScriptProcessor(4096, 1, 1);
  recording.processor.onaudioprocess = (event) => {
    // Stop at the upload limit instead of keeping an unbounded list of samples.
    const channel = event.inputBuffer.getChannelData(0);
    if (
      WAV_HEADER_BYTES + (recording.length + channel.length) * 2 >
      MAX_UPLOAD_BYTES
    ) {
      onInterrupted("The recording exceeds 100 MB.");
      return;
    }
    const samples = new Float32Array(channel);
    recording.chunks.push(samples);
    recording.length += samples.length;
  };

  recording.source.connect(recording.processor);
  recording.processor.connect(recording.context.destination);
  return recording.context;
}

/**
 * Encode the captured mono samples at the microphone context's sample rate.
 * @param {Recording} recording
 */
export function recordingToWav(recording) {
  if (!recording.context || !recording.length)
    throw new Error("The recording contains no audio.");
  if (WAV_HEADER_BYTES + recording.length * 2 > MAX_UPLOAD_BYTES) {
    throw new Error("The recording exceeds 100 MB.");
  }

  return encodeWav(recording.chunks, recording.context.sampleRate);
}
