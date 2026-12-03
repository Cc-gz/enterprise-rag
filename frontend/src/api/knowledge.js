import request from './request'

// 多文件上传
export function uploadFiles(formData) {
  return request.post('/api/v1/knowledge/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
}

// 触发知识入库（files 不传 = 全量重建；传文件名数组 = 增量入库）
// 后端立即返回，实际进度通过 getIngestStatus 轮询
export function triggerIngest(files) {
  return request.post('/api/v1/knowledge/ingest', files ? { files } : undefined)
}

// 查询后台入库任务状态
export function getIngestStatus() {
  return request.get('/api/v1/knowledge/ingest/status')
}

// 查看已上传文件
export function listFiles() {
  return request.get('/api/v1/knowledge/files')
}

// 删除文件
export function deleteFile(name) {
  return request.delete(`/api/v1/knowledge/files/${encodeURIComponent(name)}`)
}
