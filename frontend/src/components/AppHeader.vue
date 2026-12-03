<template>
  <div class="app-header">
    <div class="header-title">
      <el-icon><Monitor /></el-icon>
      <span>{{ currentTitle }}</span>
    </div>
    <div class="header-right">
      <span class="label">当前身份：</span>
      <el-select
        v-model="userStore.current"
        size="small"
        style="width: 180px"
      >
        <el-option
          v-for="opt in userStore.options"
          :key="opt.value"
          :label="opt.label"
          :value="opt.value"
        />
      </el-select>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { useUserStore } from '../stores/user'

const route = useRoute()
const userStore = useUserStore()

const currentTitle = computed(() => route.meta?.title || '页面')
</script>

<style scoped>
.app-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 56px;
  padding: 0 24px;
  background: #fff;
  border-bottom: 1px solid #e5e7eb;
}
.header-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 16px;
  font-weight: 600;
  color: #111827;
}
.header-right {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  color: #6b7280;
}
</style>
