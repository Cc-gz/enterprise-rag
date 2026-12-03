import axios from 'axios'
import { ElMessage } from 'element-plus'

// 统一 axios 实例，baseURL 留空让 vite proxy 转发到后端
const request = axios.create({
  baseURL: '',
  timeout: 60000,
})

request.interceptors.response.use(
  (res) => res,
  (err) => {
    const msg = err?.response?.data?.detail || err.message || '请求失败'
    ElMessage.error(msg)
    return Promise.reject(err)
  }
)

export default request
