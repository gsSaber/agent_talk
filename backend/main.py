from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn


app = FastAPI()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    print("WebSocket client connected")

    try:
        cnt = 0
        while True:
            frame = await websocket.receive_bytes()
            cnt += 1
            print(cnt)
    except WebSocketDisconnect:
        print("WebSocket client disconnected")


if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=5174)
