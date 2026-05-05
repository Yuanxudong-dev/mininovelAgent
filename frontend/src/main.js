import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import App from './App.vue'
import './style.css'

import Home from './views/Home.vue'
import Create from './views/Create.vue'
import Novel from './views/Novel.vue'
import Reader from './views/Reader.vue'
import Settings from './views/Settings.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', component: Home },
    { path: '/create', component: Create },
    { path: '/settings', component: Settings },
    { path: '/novel/:id', component: Novel, props: true },
    { path: '/novel/:id/read', component: Reader, props: true },
  ],
})

createApp(App).use(router).mount('#app')
