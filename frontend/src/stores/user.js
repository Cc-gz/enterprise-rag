import { defineStore } from 'pinia'

// 当前登录用户（仅用于权限模拟，admin 可查全部文档，其他只能查 public）
export const useUserStore = defineStore('user', {
  state: () => ({
    current: 'admin', // 'admin' | 'public-user' | null
    options: [
      { label: '管理员 admin', value: 'admin' },
      { label: '普通用户 user1', value: 'user1' },
      { label: '普通用户 admin1', value: 'admin1' },
    ],
  }),
  actions: {
    setUser(name) {
      this.current = name
    },
  },
})
