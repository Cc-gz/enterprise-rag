<template>
  <div class="upload-page">
    <!-- 上传区 -->
    <div class="card-box upload-section">
      <div class="section-title">
        <el-icon><UploadFilled /></el-icon>
        <span>上传文件到知识库</span>
        <span class="hint">支持 PDF / TXT / DOCX，上传后自动入库</span>
      </div>

      <el-upload
        drag
        :auto-upload="false"
        v-model:file-list="fileList"
        :on-change="handleAdd"
        :on-remove="handleRemove"
        :limit="20"
        multiple
        accept=".pdf,.txt,.docx"
      >
        <el-icon class="el-icon--upload"><upload-filled /></el-icon>
        <div class="el-upload__text">
          拖拽文件到此处，或 <em>点击选择</em>
        </div>
        <template #tip>
          <div class="el-upload__tip">
            支持 .pdf / .txt / .docx，可多选，最多 20 个
          </div>
        </template>
      </el-upload>

      <div class="upload-actions">
        <div class="permission-select">
          <span class="hint">可检索权限：</span>
          <el-select v-model="permission" style="width: 170px">
            <el-option
              v-for="opt in accessOptions"
              :key="opt.value"
              :label="opt.label"
              :value="opt.value"
            />
          </el-select>
        </div>
        <el-button
          type="primary"
          :loading="uploading"
          :disabled="!fileList.length"
          @click="doUpload"
        >
          上传文件
        </el-button>
        <el-button @click="fileList = []">清空列表</el-button>
      </div>
    </div>

    <!-- 入库区 -->
    <div class="card-box ingest-section">
      <div class="section-title">
        <el-icon><Refresh /></el-icon>
        <span>重新触发入库</span>
        <span class="hint">上传时已自动入库，如需重建可手动触发</span>
      </div>
      <p class="desc">
        将 <code>data/knowledge/</code> 目录下的文件解析、切分并写入 PGVector 向量库。
      </p>
      <el-button
        type="success"
        :loading="ingesting"
        @click="doIngest"
      >
        重新入库
      </el-button>
      <div v-if="ingestResult" class="ingest-result">
        <el-alert
          type="success"
          :closable="false"
          show-icon
        >
          <template #title>
            入库完成：原始文档 <b>{{ ingestResult.document_count }}</b> 个，
            切分片段 <b>{{ ingestResult.chunk_count }}</b> 个，
            成功入库 <b>{{ ingestResult.inserted_count }}</b> 条
          </template>
        </el-alert>
      </div>
    </div>

    <!-- 已上传文件列表 -->
    <div class="card-box files-section">
      <div class="section-title">
        <el-icon><FolderOpened /></el-icon>
        <span>已上传文件</span>
        <el-button size="small" text @click="refreshFiles">刷新</el-button>
      </div>

      <el-table :data="files" v-loading="loadingFiles" stripe>
        <el-table-column prop="name" label="文件名" />
        <el-table-column prop="size" label="大小" width="120">
          <template #default="{ row }">{{ formatSize(row.size) }}</template>
        </el-table-column>
        <el-table-column prop="modified" label="修改时间" width="200">
          <template #default="{ row }">{{ formatTime(row.modified) }}</template>
        </el-table-column>
        <el-table-column prop="permission" label="可检索权限" width="130" />
        <el-table-column label="操作" width="120">
          <template #default="{ row }">
            <el-button
              type="danger"
              size="small"
              text
              @click="removeFile(row.name)"
            >
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-empty v-if="!loadingFiles && !files.length" description="暂无文件" />
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  uploadFiles,
  triggerIngest,
  getIngestStatus,
  listFiles,
  deleteFile,
} from '../api/knowledge'

const fileList = ref([])
const uploading = ref(false)
const ingesting = ref(false)
const ingestResult = ref(null)
const files = ref([])
const loadingFiles = ref(false)
// 上传文件的默认可检索权限，与后端 DEFAULT_ACCESS 保持一致
const permission = ref('admin')
const accessOptions = [
  { label: '管理员 admin', value: 'admin' },
  { label: '普通用户 regular', value: 'regular' },
]

function handleAdd(file) {
  // 过滤非允许格式（el-upload accept 只是前端提示，再校验一次）
  const ext = file.name.split('.').pop()?.toLowerCase()
  if (!['pdf', 'txt', 'docx'].includes(ext)) {
    ElMessage.warning(`不支持的格式：${file.name}`)
    fileList.value = fileList.value.filter((f) => f.uid !== file.uid)
  }
}

function handleRemove(file) {
  fileList.value = fileList.value.filter((f) => f.uid !== file.uid)
}

async function doUpload() {
  if (!fileList.value.length) return
  uploading.value = true
  ingestResult.value = null
  try {
    const formData = new FormData()
    fileList.value.forEach((f) => formData.append('files', f.raw))
    // 本次上传的文件统一使用所选权限
    formData.append('permission', permission.value)
    const res = await uploadFiles(formData)
    const d = res.data

    if (!d.saved.length) {
      ElMessage.warning('没有文件被保存，请检查文件格式')
      return
    }

    // 文件已保存：立即清空列表并刷新，入库由后端在后台增量进行，
    // 这里不阻塞等待，仅异步轮询进度展示结果
    fileList.value = []
    refreshFiles()
    ElMessage.success(`已上传 ${d.saved.length} 个文件，正在后台入库...`)
    pollIngestStatus()
  } catch (err) {
    // request.js 已弹错误
  } finally {
    uploading.value = false
  }
}

async function doIngest() {
  ingesting.value = true
  ingestResult.value = null
  try {
    // 触发全量重建，后端立即返回，进度通过轮询获取
    await triggerIngest()
    await pollIngestStatus()
    if (ingestResult.value && !ingestResult.value.document_count) {
      ElMessage.warning('data/knowledge 目录下没有可入库文件')
    }
  } catch (err) {
    // 已弹
  } finally {
    ingesting.value = false
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// 轮询后端入库状态，直到任务（含排队中的轮次）结束
async function pollIngestStatus() {
  ingesting.value = true
  try {
    let status = (await getIngestStatus()).data
    while (status.running || status.pending) {
      await sleep(1500)
      status = (await getIngestStatus()).data
    }
    if (status.error) {
      ElMessage.error(`入库失败：${status.error}`)
      return
    }
    if (status.result) {
      ingestResult.value = status.result
      ElMessage.success(
        `入库完成：${status.result.document_count} 个文档，` +
          `${status.result.chunk_count} 个片段，入库 ${status.result.inserted_count} 条`
      )
    }
  } catch (err) {
    // request.js 已弹错误
  } finally {
    ingesting.value = false
  }
}

async function refreshFiles() {
  loadingFiles.value = true
  try {
    const res = await listFiles()
    files.value = res.data
  } catch (err) {
    // 已弹
  } finally {
    loadingFiles.value = false
  }
}

async function removeFile(name) {
  try {
    await ElMessageBox.confirm(`确定删除 ${name} 吗？（将同时清除向量库数据）`, '确认删除', {
      type: 'warning',
    })
    await deleteFile(name)
    ElMessage.success('已删除')
    refreshFiles()
  } catch {
    // 取消或已被拦截
  }
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

function formatTime(ts) {
  const t = new Date(Number(ts) * 1000)
  return t.toLocaleString()
}

onMounted(refreshFiles)
</script>

<style scoped>
.upload-page {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.section-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 15px;
  font-weight: 600;
  color: #111827;
  margin-bottom: 14px;
}
.hint {
  font-size: 12px;
  color: #9ca3af;
  font-weight: normal;
}
.upload-section :deep(.el-upload-dragger) {
  padding: 30px 20px;
}
.upload-actions {
  margin-top: 14px;
  display: flex;
  gap: 10px;
  align-items: center;
}
.permission-select {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-right: auto;
}
.ingest-section .desc {
  color: #6b7280;
  font-size: 13px;
  margin-bottom: 12px;
}
.ingest-section code {
  background: #f1f5f9;
  padding: 2px 6px;
  border-radius: 4px;
  color: #1e293b;
}
.ingest-result {
  margin-top: 12px;
}
.files-section :deep(.el-empty) {
  padding: 20px 0;
}
</style>
