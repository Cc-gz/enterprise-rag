import request from './request'

// 普通 RAG 问答
export function askRAG(question, user) {
  return request.post('/api/v1/rag/ask', { question, user })
}

// Deep Agent 复杂问答
export function askComplex(question, user) {
  return request.post('/api/v1/rag/complex-cask', { question, user })
}

// 流式 RAG 问答（用 fetch + ReadableStream 手动解析 SSE）
// history 为多轮对话历史：[{ role: 'user' | 'assistant', content: string }]
export function streamAsk(question, user, history, onEvent, onDone, onError) {
  fetch('/api/v1/rag/stream-ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, user, history }),
  })
    .then(async (resp) => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
      const reader = resp.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })

        // SSE 用 \n\n 分隔事件
        const parts = buffer.split('\n\n')
        buffer = parts.pop() // 最后一段可能不完整

        for (const part of parts) {
          const line = part.split('\n').find((l) => l.startsWith('data:'))
          if (!line) continue
          try {
            const data = JSON.parse(line.slice(5).trim())
            onEvent && onEvent(data)
          } catch (e) {
            // 非 JSON 事件忽略
          }
        }
      }
      onDone && onDone()
    })
    .catch((err) => onError && onError(err))
}
