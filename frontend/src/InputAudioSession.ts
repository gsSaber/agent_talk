export { InputAudioSession }

declare global {
    interface Window {
        ort: any
        vad: any
    }
}

class InputAudioSession {
    private readonly backendWebSocketURL = 'ws://localhost:5174'
    private audioContext: AudioContext | null = null
    private inputStream: MediaStream | null = null
    private socket: WebSocket | null = null
    private readonly config = {
        sampleRate: 16000,
    }
    private readonly VAD_PARAMS = {
        vadFrameSamples: 512,
        vadConfig: {
            positiveSpeechThreshold: 0.6,
            negativeSpeechThreshold: 0.4,
            preSpeechPadMs: 30,
            redemptionMs: 500,
            minSpeechMs: 250,
            submitUserSpeechOnPause: false,
        },
    }

    async open(): Promise<void> {
        const { audioContext, frameProcessNode, inputStream } = await this.setupAudioPipeline();
        await this.ensureBackendWebSocket()
        await this.setupVAD(frameProcessNode, () => { });
        this.audioContext = audioContext;
        this.inputStream = inputStream;
    }

    async close(): Promise<void> {
        this.inputStream?.getTracks().forEach((track) => track.stop())
        this.inputStream = null

        this.socket?.close()
        this.socket = null

        if (this.audioContext) {
            await this.audioContext.close()
            this.audioContext = null
        }
    }
    
    async setupAudioPipeline(): Promise<{ audioContext: AudioContext, frameProcessNode: AudioWorkletNode, inputStream: MediaStream }> {
        const audioContext = new window.AudioContext({ sampleRate: this.config.sampleRate })
        const inputStream = await this.requestMicrophoneStream()
        const sourceNode = audioContext.createMediaStreamSource(inputStream)
        await audioContext.audioWorklet.addModule('/src/vad-processor.worklet.ts')
        const frameProcessNode = new AudioWorkletNode(audioContext, 'vad-processor', {
            processorOptions: {
                targetFrameSize: this.VAD_PARAMS.vadFrameSamples,
                targetSampleRate: this.config.sampleRate,
            },
        })
        const silentGainNode = audioContext.createGain()
        silentGainNode.gain.value = 0
        sourceNode.connect(frameProcessNode)
        frameProcessNode.connect(silentGainNode)
        silentGainNode.connect(audioContext.destination)
        return { audioContext, frameProcessNode, inputStream }
    }

    async requestMicrophoneStream(): Promise<MediaStream> {
        const constraints: MediaStreamConstraints = {
            audio: {
                channelCount: 1,
                echoCancellation: true,
                autoGainControl: true,
                noiseSuppression: false,
            },
        }

        return navigator.mediaDevices.getUserMedia(constraints)
    }

    async setupVAD(
        frameProcessNode: AudioWorkletNode,
        resetEnhancer: () => void,
    ): Promise<void> {
        const vadURL = 'https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.27/dist/silero_vad_v5.onnx'
        const vadArrayBuffer = await (await fetch(vadURL)).arrayBuffer()
        const vadSession = await window.ort.InferenceSession.create(vadArrayBuffer)
        const vadStateZeros = Array(2 * 128).fill(0)
        let vadState = new window.ort.Tensor('float32', vadStateZeros, [2, 1, 128])
        const vadSr = new window.ort.Tensor('int64', [BigInt(this.config.sampleRate)])

        const frameProcessorProcess = async (frame: Float32Array) => {
            const audioTensor = new window.ort.Tensor('float32', frame, [1, frame.length])
            const inputs = { input: audioTensor, state: vadState, sr: vadSr }
            const out = await vadSession.run(inputs)
            vadState = out.stateN
            const isSpeech = out.output.data[0]
            return { isSpeech, notSpeech: 1 - isSpeech }
        }
        const frameProcessorReset = () => {
            vadState = new window.ort.Tensor('float32', vadStateZeros, [2, 1, 128]);
            resetEnhancer();
        };
        const frameProcessor = new window.vad.FrameProcessor(
            frameProcessorProcess,
            frameProcessorReset,
            this.VAD_PARAMS.vadConfig,
            this.VAD_PARAMS.vadFrameSamples / this.config.sampleRate * 1000
        );

        const onFrameProcessorEvent = (ev: { msg: any; frame: Float32Array; probs: { isSpeech: number; }; }) => {
            switch (ev.msg) {
                case window.vad.Message.FrameProcessed:
                    if (ev.probs.isSpeech >= this.VAD_PARAMS.vadConfig.positiveSpeechThreshold) {
                        this.sendFrameToBackend(ev.frame)
                    }
                    break
                case window.vad.Message.SpeechStart:
                    break
                case window.vad.Message.SpeechEnd:
                    break
            }
        }

        frameProcessNode.port.onmessage = async (event: MessageEvent<{ type?: string; frame?: Float32Array }>) => {
            if (event.data?.type !== 'audioFrame' || !event.data.frame) {
                return
            }

            await frameProcessor.process(event.data.frame, onFrameProcessorEvent)
        }

        frameProcessor.resume()
    }

    private async ensureBackendWebSocket(): Promise<void> {
        if (this.socket?.readyState === WebSocket.OPEN) {
            return
        }

        this.socket?.close()

        this.socket = new WebSocket(this.backendWebSocketURL+'/ws')
        this.socket.binaryType = 'arraybuffer'

        await new Promise<void>((resolve, reject) => {
            const socket = this.socket
            if (!socket) {
                reject(new Error('WebSocket init failed'))
                return
            }

            const cleanup = () => {
                socket.onopen = null
                socket.onerror = null
            }

            socket.onopen = () => {
                cleanup()
                resolve()
            }
            socket.onerror = () => {
                cleanup()
                reject(new Error('WebSocket connection failed'))
            }
        })
    }

    private sendFrameToBackend(frame: Float32Array): void {
        if (this.socket?.readyState !== WebSocket.OPEN) {
            return
        }

        this.socket.send(this.float32ToInt16(frame))
    }

    private float32ToInt16(frame: Float32Array): ArrayBuffer {
        const int16 = new Int16Array(frame.length)
        for (let i = 0; i < frame.length; i++) {
            const sample = Math.max(-1, Math.min(1, frame[i] ?? 0))
            int16[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
        }
        return int16.buffer
    }
}
