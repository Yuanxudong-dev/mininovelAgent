<template>
  <div>
    <div class="page-title">创建新小说</div>
    <p class="page-subtitle">描述你的小说创意，AI 将自动生成完整作品</p>

    <div class="card" style="max-width: 700px">
      <form @submit.prevent="onSubmit">
        <div class="form-group">
          <label class="form-label">小说描述 *</label>
          <textarea
            v-model="form.prompt"
            class="form-textarea"
            rows="5"
            placeholder="例如：一个关于修仙少年逆袭的故事，主角从废柴宗门弟子一步步成为剑仙，风格热血燃向..."
            required
          ></textarea>
        </div>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px">
          <div class="form-group">
            <label class="form-label">标题 *</label>
            <input v-model="form.title" class="form-input" placeholder="给你的小说起个名字" required />
          </div>
          <div class="form-group">
            <label class="form-label">类型</label>
            <select v-model="form.genre" class="form-select">
              <option value="fantasy">奇幻</option>
              <option value="sci_fi">科幻</option>
              <option value="romance">言情</option>
              <option value="mystery">悬疑</option>
              <option value="horror">恐怖</option>
              <option value="xianxia">仙侠</option>
              <option value="wuxia">武侠</option>
              <option value="adventure">冒险</option>
              <option value="historical">历史</option>
              <option value="slice_of_life">日常</option>
              <option value="contemporary">当代</option>
            </select>
          </div>
        </div>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px">
          <div class="form-group">
            <label class="form-label">篇幅</label>
            <select v-model="form.length" class="form-select">
              <option value="short">短篇 (5章, ~5000字)</option>
              <option value="medium">中篇 (10章, ~15000字)</option>
              <option value="long">长篇 (20章, ~30000字)</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label">风格（可选）</label>
            <input v-model="form.style" class="form-input" placeholder="如：第三人称、轻松幽默" />
          </div>
        </div>

        <div class="form-group">
          <label class="form-label">预算上限 (USD)</label>
          <input v-model.number="form.budget_usd" type="number" class="form-input" min="0.5" step="0.5" />
        </div>

        <div v-if="error" style="color: var(--error); margin-bottom: 16px; font-size: 14px">
          {{ error }}
        </div>

        <button type="submit" class="btn btn-primary" :disabled="submitting" style="width: 100%">
          <span v-if="submitting" class="spinner" style="width: 16px; height: 16px; margin: 0"></span>
          {{ submitting ? '正在启动...' : '开始生成' }}
        </button>
      </form>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive } from 'vue'
import { useRouter } from 'vue-router'

const router = useRouter()
const submitting = ref(false)
const error = ref('')

const form = reactive({
  prompt: '',
  title: '',
  genre: 'fantasy',
  length: 'medium',
  style: '',
  budget_usd: 5.0,
})

async function onSubmit() {
  if (!form.prompt.trim() || !form.title.trim()) return
  submitting.value = true
  error.value = ''

  try {
    // Check API key is configured
    const checkRes = await fetch('/api/settings/check')
    const checkData = await checkRes.json()
    if (!checkData.configured) {
      router.push('/settings')
      return
    }

    const res = await fetch('/api/novels', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(form),
    })
    if (!res.ok) {
      const data = await res.json()
      throw new Error(data.detail || '创建失败')
    }
    const data = await res.json()
    router.push(`/novel/${data.id}`)
  } catch (e) {
    error.value = e.message
  } finally {
    submitting.value = false
  }
}
</script>
