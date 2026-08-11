import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import electron from "vite-plugin-electron/simple";

export default defineConfig({
  plugins: [
    react(),
    electron({
      main: { entry: "electron/main.ts" },
      preload: {
        input: "electron/preload.ts",
        // Preload scripts run in a CommonJS context — Electron loads them
        // before the module system exists, so `import` is not available to
        // them. This package is `"type": "module"`, which makes a plain `.js`
        // file ESM, so the extension has to say otherwise: without this the
        // bundle is CommonJS content in an `.mjs` file and every window starts
        // with "require is not defined in ES module scope" and no bridge.
        vite: {
          build: {
            rollupOptions: {
              output: { format: "cjs", entryFileNames: "preload.cjs" },
            },
          },
        },
      },
    }),
  ],
  // Relative base: the packaged app loads from file://, where absolute paths
  // resolve against the filesystem root and every asset 404s.
  base: "./",
  build: { outDir: "dist", emptyOutDir: true, target: "es2022" },
  server: { port: 5273, strictPort: true },
});
