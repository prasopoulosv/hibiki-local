// The conversation in this browser tab, kept in sessionStorage like the gallery
// (gallery.js), so a refresh keeps it and closing the tab clears it. A video still
// being recorded when the page reloads is watched for again.

const key = (persona) => `hibiki-chat:${persona}`;

export function loadConversation(storage, persona, greeting) {
  try {
    const saved = JSON.parse(storage.getItem(key(persona)) || 'null');
    const messages = Array.isArray(saved?.messages)
      ? saved.messages.filter((m) => m && typeof m.message === 'string' && typeof m.sender === 'string')
      : [];
    if (!messages.length) return { messages: [greeting], pendingVideo: null };
    const pending = saved.pendingVideo;
    const pendingVideo = pending && typeof pending.uuid === 'string' && typeof pending.startedAt === 'number' ? pending : null;
    // A recording the page no longer watches would spin forever: say it's late instead.
    return {
      messages: messages.map((message, index) => {
        const previous = messages[index - 1];
        const restored = { ...message };
        if (!message.question && message.sender !== 'System' && message.sender !== 'User' && previous?.sender === 'User') {
          restored.question = previous.message;
        }
        if (message.videoStatus === 'recording' && message.videoJob !== pendingVideo?.uuid) {
          restored.videoStatus = 'late';
        }
        return restored;
      }),
      pendingVideo,
    };
  } catch {
    return { messages: [greeting], pendingVideo: null };
  }
}

export function saveConversation(storage, persona, conversation) {
  if (!storage) return false;
  try {
    storage.setItem(key(persona), JSON.stringify(conversation));
    return true;
  } catch {
    return false; // Full or refused: the conversation just won't survive a refresh.
  }
}
