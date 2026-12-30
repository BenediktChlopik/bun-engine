// the microphone's samples, 20 ms at a time, to the page
registerProcessor("mic", class extends AudioWorkletProcessor {
  constructor() { super(); this.size = Math.round(sampleRate / 50); this.some = new Float32Array(this.size); this.at = 0; }
  process(inputs) {
    for (const x of inputs[0][0] || []) {
      this.some[this.at++] = x;
      if (this.at === this.size) { this.port.postMessage(this.some.slice()); this.at = 0; }
    }
    return true;
  }
});
