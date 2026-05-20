<script setup lang="ts">
import { ref } from 'vue'

const cnt = ref(0)


</script>

<template>
  <h1 @click="addCnt">{{cnt}}</h1>
</template>

<style scoped></style>
