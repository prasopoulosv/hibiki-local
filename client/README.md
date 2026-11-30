# Hibiki-AI Client

Part of [Hibiki](../README.md). To run the whole system, use `python hibiki.py` from the repo root.

Hibiki-AI is an innovative project that combines artificial intelligence with cultural heritage, creating an interactive experience that bridges the past and present. This client application is built using React and Vite, providing a fast and modern development experience.

## Features

- Interactive map navigation with detailed site information.
- Side-by-side historical and present-day image comparisons.
- AI-powered chatbot for interactive Q&A.
- Educational resources and historical context.
- Mobile-responsive design for accessible learning anywhere.

## Getting Started

Follow these steps to set up and run the project locally:

### Prerequisites

- Node.js 20 or newer
- npm or yarn package manager

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AIISLab/Hibiki
   cd Hibiki/client
   ```

2. Install dependencies:
   ```bash
   npm install
   # or
   yarn install
   ```

3. Start the development server:
   ```bash
   npm run dev
   # or
   yarn dev
   ```

4. Open your browser and navigate to `http://127.0.0.1:5173`.

### Building for Production

To create an optimized production build, run:
```bash
npm run build
# or
yarn build
```

The build output will be located in the `dist` directory.

### Previewing the Production Build

To preview the production build locally:
```bash
npm run preview
# or
yarn preview
```

## Project Structure

```
client/
├── public/               # Static assets (images, logos, etc.)
├── src/                  # Source code
│   ├── components/       # React components
│   ├── assets/           # Additional assets
│   ├── App.jsx           # Main application component
│   ├── main.jsx          # Application entry point
│   └── index.css         # Global styles
├── .gitignore            # Git ignore rules
├── package.json          # Project metadata and dependencies
├── vite.config.js        # Vite configuration
└── README.md             # Project documentation
```

## Learn More

- [React Documentation](https://reactjs.org/)
- [Vite Documentation](https://vitejs.dev/)
- [Hibiki Project Overview](../README.md)

Happy coding!
