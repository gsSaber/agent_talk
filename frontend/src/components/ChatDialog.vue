<script setup lang="ts">
import { ref, onMounted, nextTick } from 'vue'
import { InputAudioSession } from '../InputAudioSession'

const messages = ref<{type: string, text: string}[]>([])
const dialogRef = ref<HTMLElement | null>(null)

onMounted(() => {
  const inputSession = new InputAudioSession()
  inputSession.onMessage = (msg: any) => {
    const last = messages.value[messages.value.length - 1]
    if (!last || last.type !== msg.type) {
      messages.value.push({ type: msg.type, text: msg.text ?? '' })
    } else {
      last.text += msg.text ?? ''
    }
    nextTick(() => {
      if (dialogRef.value) {
        dialogRef.value.scrollTop = dialogRef.value.scrollHeight
      }
    })
  }
  inputSession.open()
})
</script>

<template>
  <div class="chat-dialog" ref="dialogRef">
    <div v-for="(msg, index) in messages" :key="index" class="msg-item">
      <span v-if="msg.type === 'User'" style="color: blue"><strong>User:</strong> {{ msg.text }}</span>
      <span v-else-if="msg.type === 'Ai'" style="color: green"><strong>AI:</strong> {{ msg.text }}</span>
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
</style>