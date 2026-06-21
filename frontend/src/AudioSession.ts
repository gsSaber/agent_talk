declare global {
    interface Window {
        ort: any
        vad: any
    }
}

class AudioSession {
    
    private readonly backendWebSocketURL = 'ws://localhost:5174'
    private audioContext: AudioContext | null = null
    private inputStream: MediaStream | null = null
    private socket: WebSocket | null = null
    private readonly config = {
        sampleRate: 16000,
    }
    private readonly VAD_PARAMS = {
        vadFrameSamples: 512,
        vadNegativeFramesBeforeEnd: 50,
        vadConfig: {
            positiveSpeechThreshold: 0.6,
            negativeSpeechThreshold: 0.4,
            redemptionMs: 500,
            minSpeechMs: 250,
            submitUserSpeechOnPause: false,
        },
    }
    private readonly MAX_VAD_QUEUE_FRAMES = 16;
    public onMessage?: (msg: any) => void;
    //以下是关于tts播放的变量
    private audioBufferSources: AudioBufferSourceNode[] = [];
    private audioTimeToPlay = 0;

    async open(): Promise<void> {
        const { audioContext, frameProcessNode, inputStream } = await this.setupAudioPipeline();
        await this.ensureBackendWebSocket()
        await this.setupVAD(frameProcessNode);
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
        frameProcessNode: AudioWorkletNode
    ): Promise<void> {
        const vadURL = 'https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.27/dist/silero_vad_v5.onnx'
        const vadArrayBuffer = await (await fetch(vadURL)).arrayBuffer()
        const vadSession = await window.ort.InferenceSession.create(vadArrayBuffer)
        const vadStateZeros = Array(2 * 128).fill(0)
        let vadState = new window.ort.Tensor('float32', vadStateZeros, [2, 1, 128])
        const vadSr = new window.ort.Tensor('int64', [BigInt(this.config.sampleRate)])

        const vadHelpers = {
            negEndCounterEnabled: false,
            negEndCounter: 0
        };

        const preSpeechQueue: Float32Array[] = [];
        let isSpeechOngoing = false;
        const frameProcessorProcess = async (frame: Float32Array) => {
            const audioTensor = new window.ort.Tensor('float32', frame, [1, frame.length])
            const inputs = { input: audioTensor, state: vadState, sr: vadSr }
            const out = await vadSession.run(inputs)
            vadState = out.stateN
            const isSpeech = out.output.data[0]
            // 返回 web.ts 原版所需的 isSpeech 与 notSpeech
            return { isSpeech, notSpeech: 1 - isSpeech }
        }
        
        const frameProcessorReset = () => {
            vadState = new window.ort.Tensor('float32', vadStateZeros, [2, 1, 128]);
            console.log("VAD state has been reset");
        };
        
        const frameProcessor = new window.vad.FrameProcessor(
            frameProcessorProcess,
            frameProcessorReset,
            this.VAD_PARAMS.vadConfig,
            this.VAD_PARAMS.vadFrameSamples / this.config.sampleRate * 1000
        );

        const onFrameProcessorEvent = (ev: { msg: any; frame: Float32Array; probs: { notSpeech: number; isSpeech:number; }; }) => {
            switch (ev.msg) {
                case window.vad.Message.FrameProcessed:
                    const is = Number(ev?.probs?.isSpeech ?? 0);
                    if(is > this.VAD_PARAMS.vadConfig.positiveSpeechThreshold) {
                        while (preSpeechQueue.length > 0) {
                            const preFrame = preSpeechQueue.shift()!;
                            this.sendFrameToBackend(preFrame);
                        }
                        this.sendFrameToBackend(ev.frame);
                    } else {
                        if(!isSpeechOngoing && preSpeechQueue.length < 3)
                            preSpeechQueue.push(ev.frame);
                    }
                    if (vadHelpers.negEndCounterEnabled) {
                        const ns = Number(ev?.probs?.notSpeech ?? 0);
                        const nsHigh = ns > (1 - this.VAD_PARAMS.vadConfig.negativeSpeechThreshold);
                        vadHelpers.negEndCounter = nsHigh ? (vadHelpers.negEndCounter + 1) : 0;
                        if (vadHelpers.negEndCounter > this.VAD_PARAMS.vadNegativeFramesBeforeEnd) {
                            this.socket?.send(JSON.stringify({action:'vad_speech_end'}));
                            console.log('end0');
                            vadHelpers.negEndCounterEnabled = false;
                            vadHelpers.negEndCounter = 0;
                        }
                    }
                    break

                case window.vad.Message.SpeechRealStart:
                    isSpeechOngoing = true;
                    vadHelpers.negEndCounterEnabled = true;
                    vadHelpers.negEndCounter = 0;
                    break

                case window.vad.Message.SpeechEnd:
                    isSpeechOngoing = false;
                    this.socket?.send(JSON.stringify({action:'vad_speech_end'}))
                    console.log('end1')
                    vadHelpers.negEndCounterEnabled = false;
                    vadHelpers.negEndCounter = 0;
                    break
            }
        }

        const frameQueue: Float32Array[] = [];
        let isProcessingFrameQueue = false;

        frameProcessNode.port.onmessage = async (event: MessageEvent<{ type?: string; frame?: Float32Array }>) => {
            if (event.data?.type === 'audioFrame' && event.data.frame) {
                const frame = event.data.frame as Float32Array;
                
                // 将送给后端的音频上报独立于 VAD 的结果而实时全量发送（与 web.ts 逻辑同步）
                // this.sendFrameToBackend(frame);
                
                if (frameQueue.length >= this.MAX_VAD_QUEUE_FRAMES) {
                    frameQueue.splice(0, frameQueue.length - this.MAX_VAD_QUEUE_FRAMES + 1);
                }
                frameQueue.push(frame);

                if (isProcessingFrameQueue) {
                    return;
                }

                isProcessingFrameQueue = true;
                try {
                    while (frameQueue.length > 0) {
                        const queuedFrame = frameQueue.shift();
                        if (!queuedFrame) {
                            continue;
                        }
                        await frameProcessor.process(queuedFrame, onFrameProcessorEvent);
                    }
                } finally {
                    isProcessingFrameQueue = false;
                }
            }
        }

        frameProcessor.resume()
        console.log("vad已经准备好了")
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
                
                socket.onmessage = async (event) => {
                    try {
                        if(typeof event.data === 'string') {
                            const data = JSON.parse(event.data);
                            this.onMessage?.(data);
                        } else if(event.data instanceof ArrayBuffer) {
                            this.handleAudioChunk(event.data);
                        }
                    } catch(e) {}
                }
                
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

    private handleAudioChunk(pcm_chunk_int16: ArrayBuffer): void {
        if (!this.audioContext) {
            throw new Error('Session not started');
        }
        const int16 = new Int16Array(pcm_chunk_int16);
        if (int16.length === 0) return;
        const float32 = new Float32Array(int16.length);
        int16.forEach((value, index) => {
            float32[index] = value / 32768;
        });
        // Schedule audio play
        const buffer = this.audioContext.createBuffer(1, float32.length, this.config.sampleRate);
        buffer.getChannelData(0).set(float32);
        const source = this.audioContext.createBufferSource();
        source.buffer = buffer;
        source.connect(this.audioContext.destination);
        const currentTime = this.audioContext.currentTime;
        if (this.audioTimeToPlay < currentTime) {
            this.audioTimeToPlay = currentTime;
        }
        source.start(this.audioTimeToPlay);
        this.audioTimeToPlay += buffer.duration / source.playbackRate.value;
    }
}

export { AudioSession }
