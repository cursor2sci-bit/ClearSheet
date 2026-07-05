/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Backend base URL for API requests (upload, health, etc.). No trailing slash. */
  readonly VITE_BACKEND_URL?: string;
  /** @deprecated Use VITE_BACKEND_URL */
  readonly VITE_API_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
