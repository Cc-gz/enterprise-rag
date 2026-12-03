import { defineStore } from 'pinia'

// 当前登录用户（仅用于权限模拟：admin 可查全部文档，regular 只能查 regular 文档）
export const useUserStore = defineStore('user', {
  state: () => ({
    current: 'admin', // 'admin' | 'regular'
    options: [
      { label: '管理员 admin', value: 'admin' },
      { label: '普通用户 regular', value: 'regular' },
    ],
  }),
  actions: {
    setUser(name) {
      this.current = name
    },
  },
})
