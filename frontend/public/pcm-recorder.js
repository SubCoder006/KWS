// AudioWorklet that forwards raw microphone samples (Float32) to the main thread.
// Raw PCM (instead of MediaRecorder) avoids lossy codecs, which would change the
// audio the model sees compared with its training data.
class PcmRecorder extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0)); // copy: the engine reuses its buffer
    return true;
  }
}
registerProcessor("pcm-recorder", PcmRecorder);
