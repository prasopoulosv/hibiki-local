import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // The launcher passes the Service's port for this run (it moves when taken).
    proxy: { '/config.json': { target: `http://127.0.0.1:${process.env.HIBIKI_SERVICE_PORT || 5002}`, changeOrigin: true } },
  },
})
