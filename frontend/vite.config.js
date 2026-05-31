import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    open: true,
    proxy: {
      // Forward /api calls to the Node backend during development
      "/api": {
        target: "http://localhost:3000",
        changeOrigin: true,
        secure: false,
      },
      // Health check endpoint
      "/health": {
        target: "http://localhost:3000",
        changeOrigin: true,
        secure: false,
      },
      // Serve enhanced output images from the Node backend
      "/outputs": {
        target: "http://localhost:3000",
        changeOrigin: true,
        secure: false,
      },
    },
  },
});
