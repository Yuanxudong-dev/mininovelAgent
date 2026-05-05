<template>
  <div>
    <div class="page-title">小说列表</div>
    <p class="page-subtitle">管理已生成和正在生成的小说</p>

    <div v-if="loading" class="loading">
      <div class="spinner"></div>
      <span>加载中...</span>
    </div>

    <div v-else>
      <!-- 正在生成 -->
      <div v-if="generating.length > 0" style="margin-bottom: 40px">
        <div class="section-header">
          <span class="section-dot pulse"></span>
          <span>正在生成 ({{ generating.length }})</span>
        </div>
        <div class="novels-grid">
          <router-link
            v-for="novel in generating"
            :key="novel.dir_name"
            :to="`/novel/${novel.dir_name}`"
            class="card novel-card generating-card"
          >
            <div class="novel-card-title">{{ novel.title }}</div>
            <div class="gen-progress">
              <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 6px">
                <span>{{ statusLabel(novel.status) }}</span>
                <span>{{ novel.progress || 0 }}%</span>
              </div>
              <div class="progress-bar-track">
                <div class="progress-bar-fill" :style="{ width: (novel.progress || 0) + '%' }"></div>
              </div>
            </div>
            <div class="novel-card-meta">
              <span>{{ novel.current_chapter }}/{{ novel.target_chapters }} 章</span>
              <span v-if="novel.word_count > 0">{{ formatWords(novel.word_count) }} 字</span>
            </div>
          </router-link>
        </div>
      </div>

      <!-- 已完成 -->
      <div v-if="completed.length > 0">
        <div class="section-header">
          <span>已完成 ({{ completed.length }})</span>
        </div>
        <div class="novels-grid">
          <router-link
            v-for="novel in completed"
            :key="novel.dir_name"
            :to="`/novel/${novel.dir_name}/read`"
            class="card novel-card"
          >
            <div class="novel-card-title">{{ novel.title }}</div>
            <div class="novel-card-meta">
              <span class="novel-card-status status-completed">已完成</span>
              <span>{{ novel.current_chapter }} 章</span>
              <span>{{ formatWords(novel.word_count) }} 字</span>
            </div>
          </router-link>
        </div>
      </div>

      <!-- 失败 -->
      <div v-if="failed.length > 0" style="margin-top: 40px">
        <div class="section-header">
          <span>生成失败 ({{ failed.length }})</span>
        </div>
        <div class="novels-grid">
          <router-link
            v-for="novel in failed"
            :key="novel.dir_name"
            :to="`/novel/${novel.dir_name}`"
            class="card novel-card"
          >
            <div class="novel-card-title">{{ novel.title }}</div>
            <div class="novel-card-meta">
              <span class="novel-card-status status-error">失败</span>
            </div>
          </router-link>
        </div>
      </div>

      <!-- 空 -->
      <div v-if="novels.length === 0" class="empty">
        <div class="empty-icon">&#128214;</div>
        <div class="empty-text">还没有小说，开始创作吧</div>
        <router-link to="/create" class="btn btn-primary">创建第一本小说</router-link>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'

const novels = ref([])
const loading = ref(true)
let pollTimer = null

const generating = computed(() =>
  novels.value.filter(n => !['completed', 'failed', 'error'].includes(n.status))
)
const completed = computed(() =>
  novels.value.filter(n => n.status === 'completed')
)
const failed = computed(() =>
  novels.value.filter(n => ['failed', 'error'].includes(n.status))
)

async function fetchNovels() {
  try {
    const res = await fetch('/api/novels')
    const data = await res.json()
    novels.value = data.novels || []
  } catch (e) {
    console.error('Failed to load novels:', e)
  } finally {
    loading.value = false
  }
}

function statusLabel(status) {
  const map = {
    completed: '已完成',
    requirements: '需求分析中',
    world: '构建世界观',
    characters: '设计角色',
    outline: '规划大纲',
    chapters_start: '写作中',
    chapter_written: '写作中',
    export: '导出中',
    generating: '生成中',
    running: '生成中',
    failed: '失败',
    error: '失败',
  }
  return map[status] || status
}

function formatWords(n) {
  if (n >= 10000) return (n / 10000).toFixed(1) + '万'
  if (n >= 1000) return (n / 1000).toFixed(1) + 'k'
  return String(n)
}

onMounted(() => {
  fetchNovels()
  pollTimer = setInterval(fetchNovels, 3000)
})

onUnmounted(() => {
  if (pollTimer) clearInterval(pollTimer)
})
</script>

<style scoped>
.section-header {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 16px;
  font-weight: 600;
  margin-bottom: 16px;
  color: var(--text-dim);
}
.section-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--warn);
}
.section-dot.pulse {
  animation: pulse 1.5s ease-in-out infinite;
}
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.3; }
}
.generating-card {
  border-color: var(--warn) !important;
}
.gen-progress {
  margin: 12px 0;
}
</style>
