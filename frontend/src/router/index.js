import { createRouter, createWebHashHistory } from 'vue-router'

const routes = [
  {
    path: '/',
    redirect: '/chat',
  },
  {
    path: '/chat',
    name: 'Chat',
    component: () => import('../views/Chat.vue'),
    meta: { title: '智能问答', icon: 'ChatDotRound' },
  },
  {
    path: '/upload',
    name: 'Upload',
    component: () => import('../views/Upload.vue'),
    meta: { title: '文件上传', icon: 'UploadFilled' },
  },
]

const router = createRouter({
  history: createWebHashHistory(),
  routes,
})

export default router
