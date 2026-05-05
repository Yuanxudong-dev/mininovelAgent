<template>
  <div>
    <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 24px">
      <div>
        <div class="page-title">{{ title }}</div>
        <p class="page-subtitle" style="margin-bottom: 0">共 {{ chapters.length }} 章 · 在线阅读</p>
      </div>
      <router-link to="/" class="btn btn-secondary">返回列表</router-link>
    </div>

    <div v-if="loading" class="loading">
      <div class="spinner"></div>
      <span>加载中...</span>
    </div>

    <div v-else class="reader-layout">
      <!-- Sidebar -->
      <div class="chapter-sidebar">
        <div style="font-weight: 600; margin-bottom: 12px; font-size: 14px; color: var(--text-dim)">
          章节目录
        </div>
        <button
          v-for="ch in chapters"
          :key="ch.chapter_number"
          :class="['chapter-item', { active: ch.chapter_number === activeChapter }]"
          @click="selectChapter(ch.chapter_number)"
        >
          第{{ ch.chapter_number }}章 · {{ ch.title.replace(/^第.*章[:：]?\s*/, '') }}
        </button>
      </div>

      <!-- Content -->
      <div class="chapter-content" v-if="chapterContent" v-html="renderedContent"></div>
      <div v-else class="chapter-content" style="color: var(--text-dim)">
        选择一个章节开始阅读
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { marked } from 'marked'

const props = defineProps({ id: String })

const title = ref('')
const chapters = ref([])
const activeChapter = ref(1)
const chapterContent = ref('')
const chapterTitle = ref('')
const loading = ref(true)

// Configure marked
marked.setOptions({
  breaks: true,
  gfm: true,
})

const renderedContent = computed(() => {
  if (!chapterContent.value) return ''
  return marked.parse(chapterContent.value)
})

async function fetchNovel() {
  try {
    const res = await fetch(`/api/novels/${props.id}`)
    if (res.ok) {
      const data = await res.json()
      title.value = data.title || props.id
    }
  } catch (e) {
    console.error(e)
  }
}

async function fetchChapters() {
  try {
    const res = await fetch(`/api/novels/${props.id}/chapters`)
    if (res.ok) {
      const data = await res.json()
      chapters.value = data.chapters || []
      if (chapters.value.length > 0) {
        selectChapter(chapters.value[0].chapter_number)
      }
    }
  } catch (e) {
    console.error(e)
  } finally {
    loading.value = false
  }
}

async function selectChapter(num) {
  activeChapter.value = num
  chapterContent.value = ''
  window.scrollTo({ top: 0, behavior: 'smooth' })
  try {
    const res = await fetch(`/api/novels/${props.id}/chapters/${num}`)
    if (res.ok) {
      const data = await res.json()
      chapterContent.value = data.content
      chapterTitle.value = data.title
    }
  } catch (e) {
    console.error(e)
  }
}

onMounted(() => {
  fetchNovel()
  fetchChapters()
})
</script>
