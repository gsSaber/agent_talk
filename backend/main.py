import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

from paraformer_zh import ParaformerZH
from langchain_openai import ChatOpenAI
from edge_tts_client import EdgeTTS

app = FastAPI()
asr = ParaformerZH(device="cpu")
tts = EdgeTTS(voice="zh-CN-XiaoxiaoNeural")  # 全局 TTS 实例


def bytetofloat32(frame: bytes) -> list[float]:
    float32_frame: list[float] = []
    for index in range(0, len(frame), 2):
        sample = int.from_bytes(frame[index : index + 2], byteorder="little", signed=True)
        if sample < 0:
            float32_frame.append(sample / 32768.0)
        else:
            float32_frame.append(sample / 32767.0)

    return float32_frame


def create_llm():
    """创建 LLM 实例"""
    return ChatOpenAI(
        model="hy3-preview",
        temperature=0.2,
        api_key="sk-YwoUo6blydWdhnMUeFxhQtqOgG7WVfndnQCNVK5zkGLp4BTt", 
        base_url='https://tokenhub.tencentmaas.com/v1'
    )


async def handle_text_chunk(text: str, websocket: WebSocket) -> None:
    """将文本块转化为音频并累积后一并发送给前端（不含 flush）"""
    audio_chunks = []
    audio_chunks.append(await tts.feed_text(text,flush=False))
    if audio_chunks:
        combined_audio = b"".join(audio_chunks)
        await websocket.send_bytes(combined_audio)


async def flush_tts_audio(websocket: WebSocket) -> None:
    """强制输出 TTS 缓冲区残余音频（仅在流结束时调用一次）"""
    audio_chunks = []
    audio_chunks.append(await tts.feed_text("", flush=True))
    if audio_chunks:
        combined_audio = b"".join(audio_chunks)
        await websocket.send_bytes(combined_audio)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    print("WebSocket client connected")
    try:
        cnt = 0
        audio_buffer = bytearray()
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message:
                payload = json.loads(message["text"])
                action = payload.get("action")
                print(f"control message: action={action}")
                if action == "vad_speech_end":
                    if audio_buffer:
                        text = asr.transcribe(bytes(audio_buffer))
                        print(f"ASR result: {text}")
                        # Send ASR result
                        await websocket.send_text(json.dumps({"type": "asr", "text": text}))
                        audio_buffer.clear()
                        
                        if text.strip():
                            # 流式调用 LLM，边生成边发送
                            llm = create_llm()
                            full_response = ""
                            async for chunk in llm.astream(text):
                                chunk_text = chunk.content
                                if chunk_text:
                                    full_response += chunk_text
                                    await websocket.send_text(json.dumps({
                                        "type": "llm_chunk", 
                                        "text": chunk_text,
                                    }))
                                    # 调用 TTS 流式合成并发送到前端
                                    await handle_text_chunk(chunk_text, websocket)
                            # LLM 流结束后，flush TTS 缓冲区残余音频
                            await flush_tts_audio(websocket)
                continue

            if "bytes" in message:
                frame = message["bytes"]
                audio_buffer.extend(frame)
                float32_frame = bytetofloat32(frame)
                cnt += 1
                print(f"{cnt}: bytes={len(frame)}, float32_samples={len(float32_frame)}, first3={float32_frame[:2]}")
                
    except WebSocketDisconnect:
        print("WebSocket client disconnected")


if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=5174)
