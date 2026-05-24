import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

from paraformer_zh import ParaformerZH
from langchain_openai import ChatOpenAI

app = FastAPI()
asr = ParaformerZH(device="cuda")
llm = ChatOpenAI(
    model="qwen3.6-max-preview",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="sk-5b848b4e4dca4299b570939338314bc8",
    streaming=True,
)


def bytetofloat32(frame: bytes) -> list[float]:
    float32_frame: list[float] = []
    for index in range(0, len(frame), 2):
        sample = int.from_bytes(frame[index : index + 2], byteorder="little", signed=True)
        if sample < 0:
            float32_frame.append(sample / 32768.0)
        else:
            float32_frame.append(sample / 32767.0)

    return float32_frame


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
                        await websocket.send_text(json.dumps({"type": "User", "text": text}))
                        audio_buffer.clear()
                        
                        if text.strip():
                            for chunk in llm.stream(text):
                                if chunk.content:
                                    await websocket.send_text(
                                        json.dumps({"type": "Ai", "text": chunk.content})
                                    )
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
