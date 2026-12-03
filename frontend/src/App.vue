<template>
  <el-container class="layout-root">
    <el-aside width="220px" class="layout-aside">
      <AppSidebar />
    </el-aside>
    <el-container>
      <el-header height="56px" class="layout-header">
        <AppHeader />
      </el-header>
      <el-main class="layout-main">
        <router-view v-slot="{ Component }">
          <transition name="fade" mode="out-in">
            <component :is="Component" />
          </transition>
        </router-view>
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup>
import AppSidebar from './components/AppSidebar.vue'
import AppHeader from './components/AppHeader.vue'
</script>

<style>
html, body, #app {
  height: 100%;
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
  background: #f5f6f8;
}
.layout-root {
  height: 100vh;
}
.layout-aside {
  background: #1f2937;
  overflow-y: auto;
}
.layout-header {
  padding: 0;
  background: #fff;
  border-bottom: 1px solid #e5e7eb;
}
.layout-main {
  padding: 20px;
  overflow-y: auto;
}
.fade-enter-active, .fade-leave-active {
  transition: opacity 0.2s;
}
.fade-enter-from, .fade-leave-to {
  opacity: 0;
}
</style>
