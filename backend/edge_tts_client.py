# -*- coding: utf-8 -*-
"""EdgeTTS 流式推理模块

基于微软 Edge TTS 云端服务，无需本地模型。
"""

import asyncio
import edge_tts
import numpy as np
from typing import AsyncIterator, Optional
import soxr
import soundfile as sf
from io import BytesIO


_END_PUNCTS = frozenset("。！？.!?\n")  # 句子结束标点
async def amp3_to_pcm(
    mp3_data: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    """异步版本：MP3 字节流 → 16-bit PCM 字节流。

    用 asyncio.create_subprocess_exec 异步驱动 ffmpeg，从 stdin 喂数据、
    从 stdout 读 PCM，不会阻塞事件循环。
    """
    if not mp3_data:
        return b""

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "mp3", "-i", "pipe:0",
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ac", str(channels), "-ar", str(sample_rate),
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await proc.communicate(mp3_data)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (code={proc.returncode}): {stderr.decode(errors='replace')}")
    return stdout

class EdgeTTS:
    """EdgeTTS 流式语音合成类"""

    def __init__(
        self,
        voice: str = "zh-CN-XiaoxiaoNeural",
        sample_rate: int = 16000,
    ):
        self.voice = voice
        self.sample_rate = sample_rate
        self._buffer: str = ""
    @staticmethod
    def _float32_to_pcm_bytes(audio_float: np.ndarray) -> bytes:
        audio_int16 = np.clip(audio_float * 32768.0, -32768, 32767).astype(np.int16)
        return audio_int16.tobytes()

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        """流式合成语音，yield MP3 音频块"""
        if not text or not text.strip():
            return
        communicate = edge_tts.Communicate(text, self.voice)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]

    def _find_end_pos(self) -> int:
        """查找缓冲区中下一个句子结束标点的位置"""
        for i, char in enumerate(self._buffer):
            if char in _END_PUNCTS:
                return i + 1
        return -1

    async def feed_text(self, text: str, flush: bool = False) -> bytes:
        """
        带标点分句的流式合成

        Args:
            text: 新文本块，会拼接到累积缓冲区
            flush: True 时强制输出缓冲区中所有文本（用于结束时）

        Yields:
            bytes: MP3 音频块
        """
        self._buffer += text
        if not self._buffer:
            return b""
        res = bytearray()
        while True:
            end_pos = self._find_end_pos()

            if end_pos == -1:
                if flush:
                    end_pos = len(self._buffer)
                else:
                    break
            if end_pos == 0:
                    return b""

            sentence = self._buffer[:end_pos]
            self._buffer = self._buffer[end_pos:]

            async for audio in self.stream_synthesize(sentence):
                res.extend(audio)
        if len(res) == 0:
            return b""
        with BytesIO(res) as audio_buffer:
            audio, src_sr = sf.read(audio_buffer, dtype="float32")
            # Resample if necessary
            if src_sr != self.sample_rate:
                audio = soxr.resample(audio, src_sr, self.sample_rate)
        return self._float32_to_pcm_bytes(audio)
