<template>
  <div class="app">
    <header class="header">
      <router-link to="/" class="logo">
        <span class="logo-icon">&#9998;</span>
        <span>MiniNovel Agent</span>
      </router-link>
      <nav>
        <router-link to="/" class="nav-link">小说列表</router-link>
        <router-link to="/create" class="nav-link nav-btn">新建小说</router-link>
        <router-link to="/settings" class="nav-link">设置</router-link>
      </nav>
    </header>
    <main class="main">
      <router-view />
    </main>
  </div>
</template>
