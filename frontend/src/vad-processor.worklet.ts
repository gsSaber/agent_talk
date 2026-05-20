interface AudioWorkletProcessorOptions {
    processorOptions?: {
        targetSampleRate?: number;
        targetFrameSize?: number;
    };
}

interface AudioWorkletMessagePort {
    postMessage(message: unknown, transfer?: Transferable[]): void;
}

declare abstract class AudioWorkletProcessor {
    readonly port: AudioWorkletMessagePort;
    constructor(options?: AudioWorkletProcessorOptions);
    abstract process(
        inputs: Float32Array[][],
        outputs: Float32Array[][],
        parameters: Record<string, Float32Array>
    ): boolean;
}

declare const sampleRate: number;
declare function registerProcessor(
    name: string,
    processorCtor: new (options?: AudioWorkletProcessorOptions) => AudioWorkletProcessor
): void;

// VAD Audio Worklet Processor with Resampling
class VADProcessor extends AudioWorkletProcessor {
    private readonly targetSampleRate: number;
    private readonly targetFrameSize: number;
    private readonly nativeSampleRate: number;
    private readonly inputBuffer: number[];
    private readonly outputBuffer: number[];

    constructor(options?: AudioWorkletProcessorOptions) {
        super(options);
        const opts = options?.processorOptions ?? {};
        this.targetSampleRate = opts.targetSampleRate ?? 16000;
        this.targetFrameSize = opts.targetFrameSize ?? 512;
        this.nativeSampleRate = sampleRate;

        this.inputBuffer = [];
        this.outputBuffer = [];
    }

    // Simple linear interpolation resampler
    private resample(inputData: number[]): Float32Array {
        if (this.nativeSampleRate === this.targetSampleRate) {
            return new Float32Array(inputData);
        }

        const ratio = this.nativeSampleRate / this.targetSampleRate;
        const outputLength = Math.floor(inputData.length / ratio);
        const output = new Float32Array(outputLength);

        for (let i = 0; i < outputLength; i++) {
            const pos = i * ratio;
            const index = Math.floor(pos);
            const frac = pos - index;

            const sample1 = inputData[index] ?? 0;
            const sample2 = inputData[Math.min(index + 1, inputData.length - 1)] ?? sample1;

            output[i] = sample1 + (sample2 - sample1) * frac;
        }

        return output;
    }

    process(
        inputs: Float32Array[][],
        _outputs: Float32Array[][],
        _parameters: Record<string, Float32Array>
    ): boolean {
        const input = inputs[0];
        const inputChannel = input?.[0];

        if (!inputChannel) {
            return true;
        }

        if (input && input.length > 0) {
            for (let i = 0; i < inputChannel.length; i++) {
                this.inputBuffer.push(inputChannel[i] ?? 0);
            }

            const minInputSamples = Math.ceil(this.targetFrameSize * this.nativeSampleRate / this.targetSampleRate);// targetSampleRate代表vad需要的采样率

            while (this.inputBuffer.length >= minInputSamples) {
                const chunk = this.inputBuffer.splice(0, minInputSamples);
                const resampled = this.resample(chunk);

                for (let i = 0; i < resampled.length; i++) {
                    this.outputBuffer.push(resampled[i] ?? 0);
                }

                while (this.outputBuffer.length >= this.targetFrameSize) {
                    const frameData = this.outputBuffer.splice(0, this.targetFrameSize);
                    const frame = new Float32Array(frameData);

                    this.port.postMessage(
                        {
                            type: 'audioFrame',
                            frame,
                        },
                        [frame.buffer]
                    );
                }
            }
        }

        return true;
    }
}

registerProcessor('vad-processor', VADProcessor);
