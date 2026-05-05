<template>
  <div>
    <div class="page-title">{{ novelInfo.title || '生成中...' }}</div>
    <p class="page-subtitle">实时生成进度</p>

    <!-- Progress bar -->
    <div style="margin-bottom: 24px">
      <div style="display: flex; justify-content: space-between; margin-bottom: 8px; font-size: 14px">
        <span>{{ currentPhase }}</span>
        <span>{{ progress }}%</span>
      </div>
      <div class="progress-bar-track">
        <div class="progress-bar-fill" :style="{ width: progress + '%' }"></div>
      </div>
    </div>

    <!-- Phase chips -->
    <div class="phases">
      <span
        v-for="phase in phases"
        :key="phase.key"
        :class="['phase-chip', phaseClass(phase.key)]"
      >
        {{ phase.label }}
      </span>
    </div>

    <!-- Stats (when completed) -->
    <div v-if="done && !error" class="stats">
      <div class="stat">
        <div class="stat-value">{{ chapters.length }}</div>
        <div class="stat-label">章节</div>
      </div>
      <div class="stat">
        <div class="stat-value">{{ totalWords }}</div>
        <div class="stat-label">总字数</div>
      </div>
      <div class="stat">
        <div class="stat-value">${{ cost.toFixed(4) }}</div>
        <div class="stat-label">API 费用</div>
      </div>
    </div>

    <!-- Error -->
    <div v-if="error" class="card" style="border-color: var(--error); margin-bottom: 24px">
      <div style="color: var(--error); font-weight: 600; margin-bottom: 8px">生成失败</div>
      <div style="font-size: 14px; color: var(--text-dim)">{{ error }}</div>
    </div>

    <!-- Read button -->
    <div v-if="done && !error" style="margin-bottom: 24px">
      <router-link :to="`/novel/${id}/read`" class="btn btn-primary">
        &#128214; 阅读小说
      </router-link>
    </div>

    <!-- Log stream -->
    <div class="log-stream" ref="logContainer">
      <div v-for="(log, i) in logs" :key="i" class="log-entry">
        <span class="log-phase">[{{ log.label || log.phase }}]</span>
        <span class="log-msg">{{ log.message }}</span>
      </div>
      <div v-if="logs.length === 0" class="log-entry">
        <span class="log-phase">[连接]</span>
        <span class="log-msg">等待生成开始...</span>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, nextTick } from 'vue'

const props = defineProps({ id: String })

const phases = [
  { key: 'requirements', label: '需求分析' },
  { key: 'world', label: '世界观' },
  { key: 'characters', label: '角色设计' },
  { key: 'outline', label: '大纲' },
  { key: 'chapters_start', label: '写作中' },
  { key: 'completed', label: '已完成' },
]

const progress = ref(0)
const currentPhase = ref('加载中...')
const logs = ref([])
const done = ref(false)
const error = ref('')
const chapters = ref([])
const cost = ref(0)
const novelInfo = ref({})
const logContainer = ref(null)
let pollTimer = null

const phaseOrder = ['requirements', 'world', 'characters', 'outline', 'chapters_start', 'chapter_written', 'completed']

const totalWords = computed(() => {
  let total = 0
  for (const ch of chapters.value) {
    total += ch.word_count || 0
  }
  if (total >= 10000) return (total / 10000).toFixed(1) + '万'
  if (total >= 1000) return (total / 1000).toFixed(1) + 'k'
  return String(total)
})

function phaseClass(key) {
  const curIdx = phaseOrder.indexOf(currentPhase.value)
  const keyIdx = phaseOrder.indexOf(key)
  if (key === 'completed' && done.value && !error.value) return 'done'
  if (keyIdx < curIdx || (done.value && keyIdx <= curIdx)) return 'done'
  if (keyIdx === curIdx) return 'active'
  return ''
}

async function pollProgress() {
  try {
    const res = await fetch(`/api/novels/${props.id}`)
    if (!res.ok) return
    const data = await res.json()

    novelInfo.value = data
    progress.value = data.progress || 0
    done.value = data.done || false
    error.value = data.error || ''

    if (data.logs && data.logs.length > 0) {
      logs.value = data.logs
    }

    // Map status to display phase
    const statusLabels = {
      starting: '启动中',
      requirements: '需求分析',
      world: '世界观构建',
      characters: '角色设计',
      outline: '情节大纲',
      chapters_start: '章节写作',
      chapter_written: '章节写作',
      export: '导出小说',
      completed: '已完成',
      error: '生成失败',
      idle: '空闲',
    }
    currentPhase.value = statusLabels[data.status] || data.status || '加载中...'

    // If completed, fetch chapters
    if (done.value && !error.value) {
      fetchChapters()
    }

    // Stop polling if done
    if (done.value && pollTimer) {
      clearInterval(pollTimer)
      pollTimer = null
    }

    // Scroll log to bottom
    nextTick(() => {
      if (logContainer.value) {
        logContainer.value.scrollTop = logContainer.value.scrollHeight
      }
    })
  } catch (e) {
    console.error('Poll error:', e)
  }
}

async function fetchChapters() {
  try {
    const res = await fetch(`/api/novels/${props.id}/chapters`)
    if (res.ok) {
      const data = await res.json()
      chapters.value = data.chapters || []
    }
  } catch (e) {
    console.error(e)
  }
}

onMounted(() => {
  pollProgress()
  pollTimer = setInterval(pollProgress, 2000)
})

onUnmounted(() => {
  if (pollTimer) {
    clearInterval(pollTimer)
  }
})
</script>
