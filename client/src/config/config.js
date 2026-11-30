// Settings the page needs. A release serves them as /config.json, so one
// built page works for any persona; `npm run dev` uses client/.env instead.
const config = {
  SERVICE_URL: import.meta.env.VITE_SERVICE_URL,
  SERVICE_URL_CHAT: import.meta.env.VITE_SERVICE_URL_CHAT,
  PERSONA: import.meta.env.VITE_PERSONA,
  PERSONA_DISPLAY_NAME: import.meta.env.VITE_PERSONA_DISPLAY_NAME,
  LANGUAGE: 'en',
  SETTINGS_URL: '',
  LISTENING_VIDEO: '',
  TALKING_VIDEO: '',
  PORTRAIT: '',
  ABOUT: '',
  SOURCES: [],
  // Set by a hosted run (python hibiki.py run --hosted): the public page.
  HOSTED: false,
  MAX_QUESTION_CHARS: 0,
  NOTICE: '',
  // The setup page's persona section, on this computer only (empty when hosted).
  ADD_PERSONA_URL: '',
  // From the persona's visitor_questions.json: buttons before the first question,
  // and suggestions while typing.
  STARTER_QUESTIONS: [],
  SUGGESTED_QUESTIONS: [],
};

export async function loadConfig() {
  try {
    const response = await fetch('/config.json', { cache: 'no-store' });
    const type = response.headers.get('content-type') || '';
    if (response.ok && type.includes('application/json')) {
      Object.assign(config, await response.json());
    }
  } catch {
    // No config.json (the dev server): keep the values from client/.env.
  }
}

export default config;
