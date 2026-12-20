/** Pass mono PCM samples to the recorder without playing them through the speakers. */
class Capture extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (channel) this.port.postMessage(channel);
    return true;
  }
}

registerProcessor("capture", Capture);
