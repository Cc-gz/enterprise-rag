import request from './request'

// 多文件上传
export function uploadFiles(formData) {
  return request.post('/api/v1/knowledge/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
}

// 触发知识入库
export function triggerIngest() {
  return request.post('/api/v1/knowledge/ingest')
}

// 查看已上传文件
export function listFiles() {
  return request.get('/api/v1/knowledge/files')
}

// 删除文件
export function deleteFile(name) {
  return request.delete(`/api/v1/knowledge/files/${encodeURIComponent(name)}`)
}
