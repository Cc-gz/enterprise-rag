<template>
  <el-menu
    :default-active="$route.path"
    router
    class="sidebar-menu"
    background-color="#1f2937"
    text-color="#cbd5e1"
    active-text-color="#ffffff"
  >
    <div class="sidebar-title">
      <el-icon :size="20"><Promotion /></el-icon>
      <span>Enterprise RAG</span>
    </div>
    <el-menu-item
      v-for="item in menuItems"
      :key="item.path"
      :index="item.path"
    >
      <el-icon><component :is="item.icon" /></el-icon>
      <span>{{ item.title }}</span>
    </el-menu-item>
  </el-menu>
</template>

<script setup>
import { computed } from 'vue'
import { useRouter } from 'vue-router'

// 从路由 meta 自动生成侧边菜单 —— 后续新增页面只需在 router 里加一条路由即可
const router = useRouter()
const menuItems = computed(() =>
  router.options.routes
    .filter((r) => r.meta && r.meta.title && !r.redirect)
    .map((r) => ({
      path: r.path,
      title: r.meta.title,
      icon: r.meta.icon || 'Document',
    }))
)
</script>

<style scoped>
.sidebar-title {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 18px 20px;
  color: #fff;
  font-size: 16px;
  font-weight: 600;
  border-bottom: 1px solid #374151;
  margin-bottom: 8px;
}
.sidebar-menu {
  border-right: none;
  height: 100%;
}
</style>
