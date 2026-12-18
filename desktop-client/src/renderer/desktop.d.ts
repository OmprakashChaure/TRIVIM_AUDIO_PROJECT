export {};

declare global {
  interface Window {
    memoDesktop: {
      getSession: () => Promise<string | null>;
      saveSession: (token: string) => Promise<void>;
      clearSession: () => Promise<void>;
      getVersion: () => Promise<string>;
      apiBase?: string | null;
    };
  }
}
