<template>
  <div>
    <div class="page-title">设置</div>
    <p class="page-subtitle">配置 API 密钥和模型参数</p>

    <div class="card" style="max-width: 700px">
      <form @submit.prevent="onSubmit">
        <div class="form-group">
          <label class="form-label">API Key *</label>
          <input
            v-model="form.api_key"
            class="form-input"
            type="password"
            placeholder="sk-ant-... 或 tp-cn-..."
            required
          />
          <div v-if="currentMasked" style="font-size: 12px; color: var(--text-dim); margin-top: 4px">
            当前已配置: {{ currentMasked }}
          </div>
        </div>

        <div class="form-group">
          <label class="form-label">Base URL（可选）</label>
          <input
            v-model="form.base_url"
            class="form-input"
            placeholder="留空使用默认 Anthropic API，或填写代理地址"
          />
        </div>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px">
          <div class="form-group">
            <label class="form-label">写作模型</label>
            <input v-model="form.model" class="form-input" placeholder="claude-sonnet-4-20250514" />
          </div>
          <div class="form-group">
            <label class="form-label">摘要模型</label>
            <input v-model="form.summary_model" class="form-input" placeholder="claude-haiku-4-20250514" />
          </div>
        </div>

        <div v-if="message" :style="{ color: messageColor, marginBottom: '16px', fontSize: '14px' }">
          {{ message }}
        </div>

        <button type="submit" class="btn btn-primary" :disabled="saving" style="width: 100%">
          <span v-if="saving" class="spinner" style="width: 16px; height: 16px; margin: 0"></span>
          {{ saving ? '保存中...' : '保存设置' }}
        </button>
      </form>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, onMounted } from 'vue'
import { useRouter } from 'vue-router'

const router = useRouter()
const saving = ref(false)
const message = ref('')
const messageColor = ref('var(--success)')
const currentMasked = ref('')

const form = reactive({
  api_key: '',
  base_url: '',
  model: 'claude-sonnet-4-20250514',
  summary_model: 'claude-haiku-4-20250514',
})

async function loadCurrent() {
  try {
    const res = await fetch('/api/settings')
    if (res.ok) {
      const data = await res.json()
      currentMasked.value = data.api_key_display || ''
      form.base_url = data.base_url || ''
      form.model = data.model || 'claude-sonnet-4-20250514'
      form.summary_model = data.summary_model || 'claude-haiku-4-20250514'
    }
  } catch (e) {
    console.error(e)
  }
}

async function onSubmit() {
  if (!form.api_key.trim()) return
  saving.value = true
  message.value = ''

  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(form),
    })
    if (!res.ok) {
      const data = await res.json()
      throw new Error(data.detail || '保存失败')
    }
    message.value = '设置已保存！'
    messageColor.value = 'var(--success)'
    form.api_key = ''
    await loadCurrent()
  } catch (e) {
    message.value = e.message
    messageColor.value = 'var(--error)'
  } finally {
    saving.value = false
  }
}

onMounted(loadCurrent)
</script>
