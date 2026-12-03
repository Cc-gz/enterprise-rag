<template>
  <div class="chat-page">
    <!-- 聊天消息区 -->
    <div class="chat-box card-box">
      <div class="chat-messages" ref="messagesRef">
        <div
          v-for="(msg, idx) in messages"
          :key="msg._key || idx"
          :class="['message-row', msg.role]"
        >
          <div class="avatar">
            <el-icon v-if="msg.role === 'user'" :size="18"><User /></el-icon>
            <el-icon v-else :size="18"><MagicStick /></el-icon>
          </div>
          <div class="bubble">
            <!-- 流式消息：原生 DOM 渲染，彻底绕过 Vue 虚拟 DOM diff -->
            <div v-if="msg.useNative" class="content" :ref="(el) => (msg._contentEl = el)"></div>
            <!-- 普通消息：继续用 Vue 插值 -->
            <div v-else class="content">{{ msg.content }}</div>
            <!-- 引用来源 -->
            <div v-if="msg.sources?.length" class="sources">
              <div class="sources-title">参考来源：</div>
              <div
                v-for="(s, i) in msg.sources"
                :key="i"
                class="source-item"
              >
                {{ i + 1 }}. {{ s.file_name }}
                <span v-if="s.page">（P{{ s.page }}）</span>
              </div>
            </div>
          </div>
        </div>
        <div v-if="loading" class="message-row assistant">
          <div class="avatar"><el-icon :size="18"><MagicStick /></el-icon></div>
          <div class="bubble"><div class="typing">思考中...</div></div>
        </div>
      </div>

      <!-- 输入区 -->
      <div class="chat-input">
        <el-input
          v-model="input"
          type="textarea"
          :autosize="{ minRows: 1, maxRows: 4 }"
          :disabled="loading"
          placeholder="输入问题，回车发送（Shift+回车换行）"
          @keydown.enter.exact.prevent="send"
        />
        <div class="input-actions">
          <el-button
            size="small"
            :type="mode === 'stream' ? 'primary' : 'default'"
            @click="mode = 'stream'"
          >
            流式
          </el-button>
          <el-button
            size="small"
            :type="mode === 'normal' ? 'primary' : 'default'"
            @click="mode = 'normal'"
          >
            普通
          </el-button>
          <el-button
            size="small"
            :type="mode === 'complex' ? 'primary' : 'default'"
            @click="mode = 'complex'"
          >
            Agent
          </el-button>
          <el-button
            type="primary"
            :loading="loading"
            :disabled="!input.trim()"
            @click="send"
          >
            <el-icon><Promotion /></el-icon> 发送
          </el-button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { nextTick, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { askRAG, askComplex, streamAsk } from '../api/rag'
import { useUserStore } from '../stores/user'

const userStore = useUserStore()

const input = ref('')
const messages = ref([
  { role: 'assistant', content: '你好，我是企业知识库助手。请输入你的问题，我会基于已入库的文档进行回答。' },
])
const loading = ref(false)
const mode = ref('stream') // 'stream' | 'normal' | 'complex'
const messagesRef = ref(null)

function scrollNow() {
  messagesRef.value && (messagesRef.value.scrollTop = messagesRef.value.scrollHeight)
}

async function send() {
  const text = input.value.trim()
  if (!text || loading.value) return

  // 提取已有对话（跳过首条欢迎语、过滤空内容），作为多轮流式问答的历史
  const history = messages.value
    .slice(1)
    .filter((m) => m.content)
    .map((m) => ({ role: m.role, content: m.content }))

  messages.value.push({ role: 'user', content: text })
  // useNative=true 表示这个消息用原生 DOM 渲染（流式专用）
  const assistantMsg = { role: 'assistant', content: '', sources: [], useNative: true }
  messages.value.push(assistantMsg)
  input.value = ''
  loading.value = true

  // 等 Vue 把 DOM 节点渲染出来，拿到原生元素引用
  await nextTick()
  const contentEl = assistantMsg._contentEl
  if (contentEl) contentEl.textContent = ''

  scrollNow()

  const user = userStore.current

  try {
    if (mode.value === 'stream') {
      // 直接用原生 DOM 操作渲染流式输出 —— 跟原生 HTML Demo 完全一致
      // 不走 Vue 虚拟 DOM diff，每次 textContent += 都是浏览器真实 reflow
      await new Promise((resolve) => {
        streamAsk(
          text,
          user,
          history,
          (evt) => {
            if (evt.type === 'token') {
              if (contentEl) contentEl.textContent += evt.content
              scrollNow()
            } else if (evt.type === 'sources') {
              assistantMsg.sources = evt.sources
            } else if (evt.type === 'error') {
              if (contentEl) contentEl.textContent += `\n\n⚠️ ${evt.message}`
              resolve()
            } else if (evt.type === 'done') {
              // 流结束后把原生 DOM 内容同步回 Vue 字段，方便后续显示/编辑
              if (contentEl) assistantMsg.content = contentEl.textContent
              resolve()
            }
          },
          () => {
            if (contentEl) assistantMsg.content = contentEl.textContent
            resolve()
          },
          (err) => {
            if (contentEl) contentEl.textContent += `\n\n⚠️ 请求失败：${err.message}`
            resolve()
          }
        )
      })
      // 流结束后切回 Vue 渲染，把 useNative 关掉
      await nextTick()
      assistantMsg.useNative = false
    } else if (mode.value === 'normal') {
      const res = await askRAG(text, user)
      assistantMsg.content = res.data.answer
      assistantMsg.sources = res.data.sources
      await nextTick()
      assistantMsg.useNative = false
    } else {
      const res = await askComplex(text, user)
      assistantMsg.content = res.data.answer
      assistantMsg.sources = res.data.sources
      await nextTick()
      assistantMsg.useNative = false
    }
  } catch (err) {
    assistantMsg.content = `⚠️ 请求失败：${err.message}`
    await nextTick()
    assistantMsg.useNative = false
  } finally {
    loading.value = false
    scrollNow()
  }
}
</script>

<style scoped>
.chat-page {
  height: calc(100vh - 56px - 40px);
}
.chat-box {
  height: 100%;
  display: flex;
  flex-direction: column;
}
.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 8px 0;
}
.message-row {
  display: flex;
  gap: 10px;
  margin-bottom: 16px;
}
.message-row.user {
  flex-direction: row-reverse;
}
.avatar {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  background: #e0e7ff;
  color: #4f46e5;
}
.message-row.user .avatar {
  background: #dcfce7;
  color: #16a34a;
}
.bubble {
  max-width: 70%;
  padding: 10px 14px;
  border-radius: 12px;
  background: #f1f5f9;
  line-height: 1.6;
  font-size: 14px;
  white-space: pre-wrap;
  word-break: break-word;
}
.message-row.user .bubble {
  background: #4f46e5;
  color: #fff;
}
.typing {
  color: #6b7280;
  font-style: italic;
}
.sources {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px dashed #cbd5e1;
  font-size: 12px;
  color: #64748b;
}
.sources-title {
  font-weight: 600;
  margin-bottom: 4px;
}
.source-item {
  line-height: 1.8;
}
.chat-input {
  border-top: 1px solid #e5e7eb;
  padding-top: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.input-actions {
  display: flex;
  gap: 8px;
  justify-content: flex-end;
  align-items: center;
}
</style>
