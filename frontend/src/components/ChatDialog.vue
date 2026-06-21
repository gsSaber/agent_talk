<script setup lang="ts">
import { ref, onMounted, nextTick } from 'vue'
import { AudioSession } from '../AudioSession'

const messages = ref<{type: 'asr' | 'llm', text: string}[]>([])
const dialogRef = ref<HTMLElement | null>(null)

function scrollToBottom() {
  nextTick(() => {
    if (dialogRef.value) {
      dialogRef.value.scrollTop = dialogRef.value.scrollHeight
    }
  })
}

onMounted(() => {
  const session = new AudioSession()
  session.onMessage = (msg: any) => {
    if (msg.type === 'asr') {
      // 用户语音转写结果
      messages.value.push({ type: 'asr', text: msg.text })
      scrollToBottom()
    } else if (msg.type === 'llm_chunk') {
      // 流式片段：开始或追加流式文本
      if(messages.value[messages.value.length - 1]?.type === 'llm') {
        messages.value[messages.value.length - 1]!.text += msg.text
      } else {
        messages.value.push({ type: 'llm', text: msg.text })
      }
      scrollToBottom()
    } 
  }
  session.open()
})
</script>

<template>
  <div class="chat-dialog" ref="dialogRef">
    <div v-for="(msg, index) in messages" :key="index" class="msg-item">
      <span v-if="msg.type === 'asr'" style="color: blue"><strong>You:</strong> {{ msg.text }}</span>
      <span v-else-if="msg.type === 'llm'" style="color: green"><strong>LLM:</strong> {{ msg.text }}</span>
    </div>

  </div>
</template>

<style scoped>
.chat-dialog {
  width: 400px;
  height: 500px;
  border: 1px solid #ccc;
  overflow-y: auto;
  padding: 10px;
  font-family: sans-serif;
}
.msg-item {
  margin: 10px 0;
}
.cursor {
  display: inline-block;
  animation: blink 1s steps(2, start) infinite;
  color: green;
  margin-left: 2px;
}
@keyframes blink {
  to {
    visibility: hidden;
  }
}
</style>