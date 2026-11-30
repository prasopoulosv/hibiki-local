import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
// Fonts, icons and Bootstrap's styles ship with the page instead of coming from CDNs,
// so visitors' browsers only talk to Hibiki. First, so the app's own styles win.
import '@fontsource/inter/400.css'
import '@fontsource/inter/500.css'
import '@fontsource/inter/600.css'
import 'bootstrap/dist/css/bootstrap.min.css'
import '@fortawesome/fontawesome-free/css/fontawesome.min.css'
import '@fortawesome/fontawesome-free/css/solid.min.css'
import '@fortawesome/fontawesome-free/css/brands.min.css'
import './index.css'
import App from './App.jsx'
import { loadConfig } from './config/config.js'
import { followSystem } from './theme.js'

followSystem()

loadConfig().then(() => {
  createRoot(document.getElementById('root')).render(
    <StrictMode>
      <App />
    </StrictMode>,
  )
})
