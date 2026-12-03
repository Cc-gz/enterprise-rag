# ---------- 构建阶段：Node 里编译 Vue 前端 ----------
FROM node:22-alpine AS build

WORKDIR /app

# 先只拷依赖清单，利用 Docker 层缓存
COPY package.json package-lock.json ./
RUN npm ci

# 再拷源码并构建，产物在 /app/dist
COPY . .
RUN npm run build

# ---------- 运行阶段：nginx 托管静态文件并反代 /api ----------
FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80
